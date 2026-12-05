// Tests the shape and indexing ops of the 2026-12-01 plan (Vedad's row): gather_nd and scatter_nd,
// the as_strided view and its gradient, bitcast, depth_to_space / space_to_depth,
// space_to_batch / batch_to_space, reverse_sequence and unique. (The leaky_relu / elu / softplus
// backward kernels and nodes are tested in tests/core/autograd_test.cpp, next to gelu and silu.)
//
// Results are compared bit for bit with the naive references in tests/reference/shape_nd.hpp (the
// ONNX / TensorFlow reshape-and-permute definitions, and float sums in the documented row-major
// order) at thread counts 1, 2, 3 and all, with sizes around the parallel grain; the sequential
// kernels are called directly on large inputs. Gradients of the copies are checked against the
// exact adjoint (the inverse op of the weights, or the reference scatter-add); last, PyTorch's
// answers (tests/reference/shape_nd_torch.hpp) and the documented examples of TensorFlow and ONNX
// for the ops torch does not have.
#include "backends/cpu/ops/indexing/scatter.hpp"
#include "backends/cpu/ops/movement/shape.hpp"
#include "backends/cpu/threads.hpp"
#include "core/dispatcher.hpp"
#include "core/registry.hpp"
#include "gradient_check.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/shape_nd.hpp"
#include "reference/shape_nd_torch.hpp"
#include "test_util.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace mensurflow;
namespace cpu = mensurflow::cpu;
namespace tr = torch_nd_reference;
using reference::Dims;
using reference::Floats;
using reference::Indices;

namespace {

const int all_threads = cpu::max_threads();

std::vector<int> thread_counts() { return {1, 2, 3, all_threads}; }

Shape shape_of(const Dims& d) { return Shape(d.begin(), d.end()); }

std::string text(const Dims& d) { return to_string(shape_of(d)); }

Tensor floats(const Floats& v, const Dims& shape) {
    return Tensor::from_vector(v, shape_of(shape));
}

Tensor leaf(const Floats& v, const Dims& shape) {
    Tensor t = floats(v, shape);
    t.set_requires_grad();
    return t;
}

Tensor ints(const Indices& v, const Dims& shape) { return Tensor::from_vector(v, shape_of(shape)); }

// Index tuples with repeats: entry e of tuple j is (j * 7919 + j / 5 + e * 31) mod size_e.
Indices tuples_for(std::int64_t count, const Dims& sizes) {
    Indices out;
    for (std::int64_t j = 0; j < count; ++j) {
        for (std::size_t e = 0; e < sizes.size(); ++e) {
            out.push_back((j * 7919 + j / 5 + static_cast<std::int64_t>(e) * 31) % sizes[e]);
        }
    }
    return out;
}

// Runs `op` at every thread count and requires the bits of `want` each time.
template <class Op> void at_every_thread_count(const Floats& want, Op op, const std::string& what) {
    for (int threads : thread_counts()) {
        cpu::set_max_threads(threads);
        test::require(test::matches_f32(op().template to_vector<float>(), want),
                      what + " threads=" + std::to_string(threads));
    }
    cpu::set_max_threads(all_threads);
}

// ---- registrations -------------------------------------------------------------------------------

void test_registered() {
    using detail::OpId;
    const auto& dispatcher = detail::Registry::instance().dispatcher();
    for (const OpId op :
         {OpId::LeakyReluBackward, OpId::EluBackward, OpId::SoftplusBackward, OpId::GatherNd,
          OpId::ScatterNd, OpId::AsStridedBackward, OpId::Bitcast, OpId::DepthToSpace,
          OpId::SpaceToDepth, OpId::SpaceToBatch, OpId::BatchToSpace, OpId::ReverseSequence,
          OpId::CountUnique, OpId::Unique}) {
        test::require(dispatcher.find({op, DeviceType::CPU, DType::F32}) != nullptr,
                      std::string("cpu ") + detail::op_name(op) + " is registered");
    }
}

// ---- gather_nd / scatter_nd -----------------------------------------------------------------------

struct NdCase {
    Dims x, index; // index's last dimension is k
    int batch_dims;
};

const std::vector<NdCase> nd_cases = {
    {{5, 4, 3}, {6, 2}, 0},          // slices of 3
    {{5, 4, 3}, {2, 3, 1}, 0},       // rows of [4, 3], leading index dimensions
    {{5, 4, 3}, {7, 3}, 0},          // single elements
    {{5, 4, 3}, {2, 0}, 0},          // k = 0: the whole tensor per tuple
    {{3, 4, 5}, {3, 2, 1}, 1},       // batch_dims 1
    {{2, 3, 4, 5}, {2, 3, 4, 1}, 2}, // batch_dims 2
    {{5000, 64}, {100000, 1}, 0},    // many rows: parallel
    {{64, 512, 128}, {3000, 2}, 0},  // rows of 128
    {{2, 100000}, {3, 1}, 0},        // few long rows: cut into pieces
    {{100, 70}, {0, 1}, 0},          // no tuples
};

void test_gather_nd() {
    for (const NdCase& c : nd_cases) {
        const Floats x = test::random_values(reference::count(c.x), 11);
        const std::int64_t k = c.index.back();
        Dims sizes(c.x.begin() + c.batch_dims, c.x.begin() + c.batch_dims + k);
        const Indices index =
            tuples_for(reference::count(Dims(c.index.begin(), c.index.end() - 1)), sizes);
        const Floats want = reference::gather_nd(x, c.x, index, c.index, c.batch_dims);
        Dims out_shape(c.index.begin(), c.index.end() - 1);
        out_shape.insert(out_shape.end(), c.x.begin() + c.batch_dims + k, c.x.end());
        test::require(gather_nd(floats(x, c.x), ints(index, c.index), c.batch_dims).shape() ==
                          shape_of(out_shape),
                      "gather_nd shape " + text(c.x));
        at_every_thread_count(
            want, [&] { return gather_nd(floats(x, c.x), ints(index, c.index), c.batch_dims); },
            "gather_nd " + text(c.x) + " index " + text(c.index));
    }
    // The sequential kernel on the large case, against the parallel one.
    const Floats x = test::random_values(5000 * 64, 12);
    Indices rows(100000);
    for (std::size_t j = 0; j < rows.size(); ++j) {
        rows[j] = static_cast<std::int64_t>((j * 7919) % 5000);
    }
    Floats seq(100000 * 64), par(100000 * 64);
    cpu::gather_rows_f32_sequential(x.data(), rows.data(), seq.data(), 100000, 64);
    cpu::gather_rows_f32_parallel(x.data(), rows.data(), par.data(), 100000, 64);
    test::require(test::matches_f32(seq, par), "gather_rows kernels");
    // Errors.
    const Tensor t = floats(test::random_values(60, 13), {5, 4, 3});
    test::require_throws<std::invalid_argument>([&] { (void)gather_nd(t, ints({5, 0}, {1, 2})); },
                                                "index out of range");
    test::require_throws<std::invalid_argument>(
        [&] { (void)gather_nd(t, ints({0, 0, 0, 0}, {1, 4})); }, "tuple longer than the rank");
    test::require_throws<std::invalid_argument>([&] { (void)gather_nd(t, ints({-1}, {1, 1})); },
                                                "negative index");
    test::require_throws<std::invalid_argument>(
        [&] { (void)gather_nd(t, ints({0, 0}, {2, 1}), 1); }, "batch dimensions differ");
    test::require_throws<std::invalid_argument>(
        [&] { (void)gather_nd(t, Tensor::zeros({2, 1}, DType::I32)); }, "I32 indices");
}

void test_scatter_nd() {
    for (const NdCase& c : nd_cases) {
        if (c.batch_dims != 0) {
            continue;
        }
        const Floats x = test::random_values(reference::count(c.x), 21);
        const std::int64_t k = c.index.back();
        const Indices index = tuples_for(reference::count(Dims(c.index.begin(), c.index.end() - 1)),
                                         Dims(c.x.begin(), c.x.begin() + k));
        Dims update_shape(c.index.begin(), c.index.end() - 1);
        update_shape.insert(update_shape.end(), c.x.begin() + k, c.x.end());
        const Floats updates = test::random_values(reference::count(update_shape), 22);
        for (bool accumulate : {false, true}) {
            const Floats want = reference::scatter_nd(x, c.x, index, c.index, updates, accumulate);
            at_every_thread_count(
                want,
                [&] {
                    return scatter_nd(floats(x, c.x), ints(index, c.index),
                                      floats(updates, update_shape), accumulate);
                },
                "scatter_nd accumulate=" + std::to_string(accumulate) + " " + text(c.x) +
                    " index " + text(c.index));
        }
    }
    // tf.scatter_nd: zeros plus the updates, repeats adding up.
    const Tensor made = scatter_nd(ints({1, 3, 1}, {3, 1}), floats({1, 2, 4}, {3}), {5});
    test::require(made.to_vector<float>() == Floats{0, 5, 0, 2, 0}, "scatter_nd into zeros");
    test::require_throws<std::invalid_argument>(
        [&] {
            (void)scatter_nd(Tensor::zeros({4, 3}), ints({0, 1}, {2, 1}), Tensor::zeros({2, 2}));
        },
        "updates of the wrong shape");
    test::require_throws<std::invalid_argument>(
        [&] { (void)scatter_nd(Tensor::zeros({4, 3}), ints({4}, {1, 1}), Tensor::zeros({1, 3})); },
        "scatter_nd index out of range");
}

void test_nd_gradients() {
    // gather_nd: x gets the weights of every tuple that read it, added up (one tuple repeats).
    const Dims xs{4, 3, 2}, is{5, 2};
    const Floats xv = test::random_values(24, 31);
    const Floats w = test::random_values(10, 32);
    const Tensor x = leaf(xv, xs);
    test::weighted_loss(gather_nd(x, ints(tr::nd_tuples, is)), w).backward();
    test::require(
        test::matches_f32(x.grad().to_vector<float>(),
                          reference::scatter_nd(Floats(24, 0.0f), xs, tr::nd_tuples, is, w, true)),
        "gather_nd gradient");
    // scatter_nd: overwritten slices of x get nothing; updates read the gradient where they went.
    const Floats w24 = test::random_values(24, 33);
    for (bool accumulate : {false, true}) {
        const Tensor xl = leaf(xv, xs);
        const Tensor ul = leaf(test::random_values(8, 34), {4, 2});
        test::weighted_loss(scatter_nd(xl, ints(tr::nd_tuples_distinct, {4, 2}), ul, accumulate),
                            w24)
            .backward();
        const Floats gx = accumulate ? w24
                                     : reference::scatter_nd(w24, xs, tr::nd_tuples_distinct,
                                                             {4, 2}, Floats(8, 0.0f), false);
        test::require(test::matches_f32(xl.grad().to_vector<float>(), gx),
                      "scatter_nd x gradient accumulate=" + std::to_string(accumulate));
        test::require(
            test::matches_f32(ul.grad().to_vector<float>(),
                              reference::gather_nd(w24, xs, tr::nd_tuples_distinct, {4, 2}, 0)),
            "scatter_nd updates gradient");
    }
    // batch_dims: the gradient of a batched gather is the batched scatter-add.
    const Tensor xb = leaf(tr::nd_batch_x, {2, 3, 4});
    const Floats wb = test::random_values(16, 35);
    test::weighted_loss(gather_nd(xb, ints(tr::nd_batch_tuples, {2, 2, 1}), 1), wb).backward();
    Floats gb(24, 0.0f);
    for (std::int64_t s = 0; s < 2; ++s) {
        for (std::int64_t j = 0; j < 2; ++j) {
            const std::int64_t row = tr::nd_batch_tuples[static_cast<std::size_t>(s * 2 + j)];
            for (std::int64_t i = 0; i < 4; ++i) {
                gb[static_cast<std::size_t>((s * 3 + row) * 4 + i)] +=
                    wb[static_cast<std::size_t>((s * 2 + j) * 4 + i)];
            }
        }
    }
    test::require(test::matches_f32(xb.grad().to_vector<float>(), gb), "batched gather gradient");
}

// ---- as_strided -------------------------------------------------------------------------------------

void test_as_strided() {
    const Floats base = test::random_values(400, 41);
    const Tensor t = floats(base, {20, 20});

    // A transposed view, a sliding window (overlapping), a stride-0 broadcast and an offset.
    struct Case {
        Dims shape, strides;
        std::int64_t offset;
    };

    for (const Case& c : std::vector<Case>{{{20, 20}, {1, 20}, 0},
                                           {{18, 3}, {1, 1}, 5},
                                           {{4, 5, 6}, {0, 7, 1}, 3},
                                           {{3, 3, 2, 2}, {40, 2, 20, 1}, 0},
                                           {{0, 5}, {1, 1}, 400},
                                           {{}, {}, 399}}) {
        const Tensor v = t.as_strided(shape_of(c.shape), shape_of(c.strides), c.offset);
        test::require(v.shares_storage(t), "as_strided is a view");
        test::require(test::matches_f32(v.to_vector<float>(),
                                        reference::as_strided(base, c.shape, c.strides, c.offset)),
                      "as_strided " + text(c.shape) + " strides " + text(c.strides));
    }
    // The default offset is the tensor's own; a view of a view reads the same storage.
    const Tensor row = t.select(0, 3);
    test::require(row.as_strided({4}, {2}).to_vector<float>() ==
                      reference::as_strided(base, {4}, {2}, 60),
                  "default storage offset");
    test::require_throws<std::invalid_argument>([&] { (void)t.as_strided({2}, {-1}, 0); },
                                                "negative stride");
    test::require_throws<std::invalid_argument>([&] { (void)t.as_strided({21, 20}, {20, 1}, 0); },
                                                "past the end of the allocation");
    test::require_throws<std::invalid_argument>([&] { (void)t.as_strided({2, 2}, {1}, 0); },
                                                "rank mismatch");
}

void test_as_strided_gradient() {
    // A sliding window over a contiguous leaf: every element gets the weights of the windows that
    // read it, added in row-major order of the view.
    const Floats base = test::random_values(64, 43);
    const Dims shape{30, 5}, strides{2, 1};
    const Floats w = test::random_values(150, 44);
    const Tensor x = leaf(base, {64});
    test::weighted_loss(x.as_strided(shape_of(shape), shape_of(strides), 0), w).backward();
    test::require(test::matches_f32(x.grad().to_vector<float>(),
                                    reference::as_strided_gradient(64, w, shape, strides, 0)),
                  "sliding window gradient");
    // A non-contiguous parent with gaps (every other column): the view also reads the gaps, which
    // are not elements of the parent and give it nothing.
    const Tensor storage = leaf(test::random_values(48, 45), {6, 8});
    const Tensor odd = storage.slice(1, 1, 8, 2); // [6, 4], strides [8, 2], offset 1
    const Dims vs{5, 3}, vstr{8, 1};
    const Floats wv = test::random_values(15, 46);
    test::weighted_loss(odd.as_strided(shape_of(vs), shape_of(vstr), 1), wv).backward();
    const Floats all = reference::as_strided_gradient(48, wv, vs, vstr, 1);
    Floats want(48, 0.0f);
    for (std::size_t r = 0; r < 6; ++r) {
        for (std::size_t c = 1; c < 8; c += 2) {
            want[r * 8 + c] = all[r * 8 + c];
        }
    }
    test::require(test::matches_f32(storage.grad().to_vector<float>(), want),
                  "gradient through a strided parent");
    // Large overlapping windows: the grouping path of strided_add at every thread count.
    const std::int64_t n = 100000;
    const Floats big = test::random_values(n, 47);
    const Dims bs{n - 16, 17}, bstr{1, 1};
    const Floats bw = test::random_values(reference::count(bs), 48);
    const Floats bwant = reference::as_strided_gradient(n, bw, bs, bstr, 0);
    for (int threads : thread_counts()) {
        cpu::set_max_threads(threads);
        const Tensor xl = leaf(big, {n});
        test::weighted_loss(xl.as_strided(shape_of(bs), shape_of(bstr), 0), bw).backward();
        test::require(test::matches_f32(xl.grad().to_vector<float>(), bwant),
                      "overlapping gradient threads=" + std::to_string(threads));
    }
    cpu::set_max_threads(all_threads);
    // Every kernel path, sequential against parallel and the reference: non-overlapping (rows of
    // stride 3), overlapping with a stride-0 outer dimension and rows of stride 4000, overlapping
    // rows of stride 1 (windows), and a stride-0 last dimension.
    for (const auto& [s, st] : std::vector<std::pair<Dims, Dims>>{{{1000, 300}, {1000, 3}},
                                                                  {{50, 4000, 3}, {0, 1, 4000}},
                                                                  {{30000, 33}, {32, 1}},
                                                                  {{2000, 7}, {3, 0}}}) {
        const std::int64_t m = reference::count(s);
        const Floats g = test::random_values(m, 49);
        const std::int64_t extent = 1000 * 1000;
        Floats seq(static_cast<std::size_t>(extent)), par(static_cast<std::size_t>(extent));
        cpu::strided_add_f32_sequential(g.data(), seq.data(), extent, 0, s.data(), st.data(),
                                        static_cast<int>(s.size()));
        cpu::strided_add_f32_parallel(g.data(), par.data(), extent, 0, s.data(), st.data(),
                                      static_cast<int>(s.size()));
        test::require(test::matches_f32(seq, par), "strided_add kernels " + text(s));
        test::require(test::matches_f32(seq, reference::as_strided_gradient(extent, g, s, st, 0)),
                      "strided_add reference " + text(s));
    }
    // An expanded parent cannot take a gradient.
    const Tensor scalar = leaf({2.0f}, {1});
    test::require_throws<std::invalid_argument>(
        [&] { (void)scalar.expand({4}).as_strided({2}, {1}, 0); }, "overlapping parent");
}

// ---- bitcast ----------------------------------------------------------------------------------------

void test_bitcast() {
    const Tensor f = floats(tr::bitcast_floats, {8});
    const auto bits = bitcast(f, DType::I32).to_vector<std::int32_t>();
    for (std::size_t i = 0; i < bits.size(); ++i) {
        test::require(bits[i] == tr::bitcast_bits[i], "float bits as I32 at " + std::to_string(i));
    }
    std::vector<std::int32_t> raw;
    for (const std::int64_t v : tr::bitcast_ints) {
        raw.push_back(static_cast<std::int32_t>(v));
    }
    test::require(
        test::matches_f32(bitcast(Tensor::from_vector(raw, {5}), DType::F32).to_vector<float>(),
                          tr::bitcast_as_floats),
        "I32 bits as F32");
    // A NaN payload survives the round trip; a transposed view is packed first.
    const std::int32_t payload = 0x7fc12345;
    float nan_value;
    std::memcpy(&nan_value, &payload, sizeof nan_value);
    const Floats special{nan_value, -0.0f, 1.5f, -3.0f, 7.0f, 0.25f};
    const Tensor sv = floats(special, {2, 3}).transpose(0, 1);
    const Tensor round = bitcast(bitcast(sv, DType::I32), DType::F32);
    test::require(test::matches_f32(round.to_vector<float>(), sv.contiguous().to_vector<float>()),
                  "round trip keeps every bit");
    test::require(round.shape() == Shape{3, 2}, "bitcast keeps the shape");
    // Same-size pairs of other dtypes.
    const std::vector<std::uint16_t> halves{0x3c00, 0x8000, 0x7e00};
    const Tensor h = Tensor::from_host(halves.data(), {3}, DType::F16);
    std::vector<std::uint16_t> back(3);
    bitcast(h, DType::BF16).copy_to_host(back.data());
    test::require(back == halves && bitcast(h, DType::BF16).dtype() == DType::BF16, "F16 -> BF16");
    const std::vector<std::uint8_t> mask{1, 0, 1};
    std::vector<std::uint8_t> bytes(3);
    bitcast(Tensor::from_host(mask.data(), {3}, DType::Bool), DType::U8).copy_to_host(bytes.data());
    test::require(bytes == mask, "Bool -> U8");
    // Large: the parallel byte copy, at every thread count.
    const Floats big = test::random_values(1 << 20, 51);
    for (int threads : thread_counts()) {
        cpu::set_max_threads(threads);
        const auto as_int = bitcast(floats(big, {1 << 20}), DType::I32).to_vector<std::int32_t>();
        test::require(std::memcmp(as_int.data(), big.data(), big.size() * sizeof(float)) == 0,
                      "large bitcast threads=" + std::to_string(threads));
    }
    cpu::set_max_threads(all_threads);
    test::require_throws<std::invalid_argument>([&] { (void)bitcast(f, DType::I64); },
                                                "different sizes");
    test::require_throws<std::invalid_argument>(
        [&] { (void)bitcast(Tensor::zeros({2}, DType::U8), DType::Bool); }, "U8 -> Bool");
    const Tensor needs = leaf({1.0f}, {1});
    test::require(!bitcast(needs, DType::F32).requires_grad(), "bitcast is not differentiable");
}

// ---- depth_to_space / space_to_depth ----------------------------------------------------------------

void test_depth_space() {
    for (const auto& [shape, block] :
         std::vector<std::pair<Dims, std::int64_t>>{{{2, 8, 3, 5}, 2},
                                                    {{1, 9, 4, 4}, 3},
                                                    {{3, 4, 1, 1}, 1},
                                                    {{4, 64, 56, 56}, 2}, // large: parallel
                                                    {{1, 16, 200, 7}, 4},
                                                    {{0, 4, 2, 2}, 2}}) {
        const Floats x = test::random_values(reference::count(shape), 61);
        const Dims space_shape{shape[0], shape[1] / (block * block), shape[2] * block,
                               shape[3] * block};
        for (const auto mode : {DepthToSpaceMode::DCR, DepthToSpaceMode::CRD}) {
            const bool crd = mode == DepthToSpaceMode::CRD;
            const std::string label = std::string(crd ? "CRD " : "DCR ") + text(shape);
            const Floats want = reference::depth_to_space(x, shape, block, crd);
            at_every_thread_count(
                want, [&] { return depth_to_space(floats(x, shape), block, mode); },
                "depth_to_space " + label);
            // space_to_depth is its inverse, and agrees with the reference on its own input.
            at_every_thread_count(
                x, [&] { return space_to_depth(floats(want, space_shape), block, mode); },
                "space_to_depth inverse " + label);
            at_every_thread_count(
                reference::space_to_depth(want, space_shape, block, crd),
                [&] { return space_to_depth(floats(want, space_shape), block, mode); },
                "space_to_depth " + label);
        }
    }
    // Sequential kernels on a large case.
    const Floats x = test::random_values(4 * 64 * 56 * 56, 62);
    for (const bool crd : {false, true}) {
        Floats seq(x.size()), par(x.size()), back_seq(x.size()), back_par(x.size());
        cpu::depth_to_space_f32_sequential(x.data(), seq.data(), 4, 16, 56, 56, 2, crd);
        cpu::depth_to_space_f32_parallel(x.data(), par.data(), 4, 16, 56, 56, 2, crd);
        cpu::space_to_depth_f32_sequential(x.data(), back_seq.data(), 4, 64, 28, 28, 2, crd);
        cpu::space_to_depth_f32_parallel(x.data(), back_par.data(), 4, 64, 28, 28, 2, crd);
        test::require(test::matches_f32(seq, par) && test::matches_f32(back_seq, back_par),
                      "depth / space kernels");
    }
    // Gradients: the inverse op of the weights.
    const Dims ds{2, 8, 2, 3};
    const Tensor xl = leaf(test::random_values(96, 63), ds);
    const Floats w = test::random_values(96, 64);
    test::weighted_loss(depth_to_space(xl, 2, DepthToSpaceMode::CRD), w).backward();
    test::require(test::matches_f32(xl.grad().to_vector<float>(),
                                    reference::space_to_depth(w, {2, 2, 4, 6}, 2, true)),
                  "depth_to_space gradient");
    const Tensor sl = leaf(test::random_values(96, 65), {2, 2, 4, 6});
    test::weighted_loss(space_to_depth(sl, 2), w).backward();
    test::require(
        test::matches_f32(sl.grad().to_vector<float>(), reference::depth_to_space(w, ds, 2, false)),
        "space_to_depth gradient");
    test::require_throws<std::invalid_argument>(
        [] { (void)depth_to_space(Tensor::zeros({1, 6, 2, 2}), 2); }, "channels not a multiple");
    test::require_throws<std::invalid_argument>(
        [] { (void)space_to_depth(Tensor::zeros({1, 1, 3, 4}), 2); }, "height not a multiple");
    test::require_throws<std::invalid_argument>(
        [] { (void)depth_to_space(Tensor::zeros({4, 2, 2}), 1); }, "not rank 4");
}

// ---- space_to_batch / batch_to_space ----------------------------------------------------------------

struct BatchCase {
    Dims shape, block, pads;
    int axis;
};

// shape seen as [batch, middle, space..., inner] for the reference.
Dims grouped(const Dims& shape, int axis, std::size_t m) {
    std::int64_t middle = 1, inner = 1;
    for (int d = 1; d < axis; ++d) {
        middle *= shape[static_cast<std::size_t>(d)];
    }
    for (std::size_t d = static_cast<std::size_t>(axis) + m; d < shape.size(); ++d) {
        inner *= shape[d];
    }
    Dims out{shape[0], middle};
    out.insert(out.end(), shape.begin() + axis, shape.begin() + axis + static_cast<int>(m));
    out.push_back(inner);
    return out;
}

void test_space_batch() {
    const std::vector<BatchCase> cases = {
        {{2, 4, 6, 3}, {2, 2}, {0, 0, 0, 0}, 1},             // NHWC, no padding
        {{2, 5, 4, 3}, {2, 2}, {1, 0, 0, 2}, 1},             // NHWC, padding
        {{2, 3, 5, 7}, {2, 3}, {1, 0, 1, 1}, 2},             // NCHW
        {{3, 10, 2}, {4}, {1, 1}, 1},                        // one blocked dimension
        {{1, 4, 4, 4, 2}, {2, 2, 2}, {0, 0, 1, 1, 0, 0}, 1}, // three
        {{8, 64, 56, 56}, {2, 2}, {0, 0, 0, 0}, 2},          // large NCHW: parallel
        {{4, 113, 57, 16}, {2, 3}, {1, 0, 2, 1}, 1},         // large NHWC with padding
    };
    for (const BatchCase& c : cases) {
        const std::size_t m = c.block.size();
        const Floats x = test::random_values(reference::count(c.shape), 71);
        const Dims g = grouped(c.shape, c.axis, m);
        const Floats want = reference::space_to_batch(x, g, c.block, c.pads);
        Dims out_shape = c.shape;
        out_shape[0] *= reference::count(c.block);
        for (std::size_t d = 0; d < m; ++d) {
            out_shape[static_cast<std::size_t>(c.axis) + d] =
                (c.shape[static_cast<std::size_t>(c.axis) + d] + c.pads[2 * d] +
                 c.pads[2 * d + 1]) /
                c.block[d];
        }
        const std::string label = text(c.shape) + " block " + text(c.block);
        const Tensor once = space_to_batch(floats(x, c.shape), c.block, c.pads, c.axis);
        test::require(once.shape() == shape_of(out_shape), "space_to_batch shape " + label);
        at_every_thread_count(
            want, [&] { return space_to_batch(floats(x, c.shape), c.block, c.pads, c.axis); },
            "space_to_batch " + label);
        // batch_to_space with crops = paddings undoes it; and agrees with its own reference on
        // other crops.
        at_every_thread_count(
            x, [&] { return batch_to_space(floats(want, out_shape), c.block, c.pads, c.axis); },
            "batch_to_space inverse " + label);
        Dims crops(2 * m, 0);
        crops[0] = 1;
        const Dims gb = grouped(out_shape, c.axis, m);
        at_every_thread_count(
            reference::batch_to_space(want, gb, c.block, crops),
            [&] { return batch_to_space(floats(want, out_shape), c.block, crops, c.axis); },
            "batch_to_space " + label);
    }
    // Sequential kernels against parallel ones on the large NHWC case.
    {
        const Dims space{113, 57}, blocked{57, 20}, block{2, 3}, before{1, 2};
        cpu::SpaceBatch g;
        g.m = 2;
        g.batch = 4;
        g.inner = 16;
        g.space = space.data();
        g.blocked = blocked.data();
        g.block = block.data();
        g.before = before.data();
        const Floats x = test::random_values(4 * 113 * 57 * 16, 72);
        const std::size_t big = 24 * 57 * 20 * 16;
        Floats seq(big), par(big), back_seq(x.size()), back_par(x.size());
        cpu::space_to_batch_f32_sequential(x.data(), seq.data(), g);
        cpu::space_to_batch_f32_parallel(x.data(), par.data(), g);
        cpu::batch_to_space_f32_sequential(seq.data(), back_seq.data(), g);
        cpu::batch_to_space_f32_parallel(seq.data(), back_par.data(), g);
        test::require(test::matches_f32(seq, par) && test::matches_f32(back_seq, back_par) &&
                          test::matches_f32(back_seq, x),
                      "space / batch kernels");
    }
    // Gradients: each is the other with paddings and crops swapped.
    const Dims xs{2, 5, 4, 3};
    const Dims pads{1, 0, 0, 2};
    const Tensor xl = leaf(test::random_values(120, 73), xs);
    const Floats w = test::random_values(8 * 3 * 3 * 3, 74);
    test::weighted_loss(space_to_batch(xl, {2, 2}, pads), w).backward();
    test::require(test::matches_f32(xl.grad().to_vector<float>(),
                                    reference::batch_to_space(w, {8, 1, 3, 3, 3}, {2, 2}, pads)),
                  "space_to_batch gradient");
    const Tensor bl = leaf(test::random_values(8 * 27, 75), {8, 3, 3, 3});
    const Floats wb = test::random_values(120, 76);
    test::weighted_loss(batch_to_space(bl, {2, 2}, pads), wb).backward();
    test::require(test::matches_f32(bl.grad().to_vector<float>(),
                                    reference::space_to_batch(wb, {2, 1, 5, 4, 3}, {2, 2}, pads)),
                  "batch_to_space gradient");
    // Errors.
    test::require_throws<std::invalid_argument>(
        [] { (void)space_to_batch(Tensor::zeros({1, 5, 4, 1}), {2, 2}); }, "not divisible");
    test::require_throws<std::invalid_argument>(
        [] { (void)batch_to_space(Tensor::zeros({3, 2, 2, 1}), {2, 2}); }, "batch not divisible");
    test::require_throws<std::invalid_argument>(
        [] { (void)batch_to_space(Tensor::zeros({4, 2, 2, 1}), {2, 2}, {3, 2, 0, 0}); },
        "crops too large");
    test::require_throws<std::invalid_argument>(
        [] { (void)space_to_batch(Tensor::zeros({2, 4, 4}), {2, 2}, {}, 2); }, "axes do not fit");
}

// ---- reverse_sequence -------------------------------------------------------------------------------

void test_reverse_sequence() {
    struct Case {
        Dims shape;
        int seq, batch;
    };

    for (const Case& c : std::vector<Case>{{{4, 3}, 0, 1},
                                           {{3, 4}, 1, 0},
                                           {{5, 2, 3}, 0, 1},
                                           {{2, 6, 3, 2}, 1, 0},
                                           {{3, 2, 5, 4}, 2, 0},   // middle dimension between
                                           {{4, 7, 6}, 2, 0},      // sequence last
                                           {{400, 64, 256}, 0, 1}, // large: parallel
                                           {{512, 3000}, 1, 0}}) {
        const Floats x = test::random_values(reference::count(c.shape), 81);
        const std::int64_t batch = c.shape[static_cast<std::size_t>(c.batch)];
        const std::int64_t length = c.shape[static_cast<std::size_t>(c.seq)];
        Indices lengths(static_cast<std::size_t>(batch));
        for (std::size_t j = 0; j < lengths.size(); ++j) {
            lengths[j] =
                static_cast<std::int64_t>((j * 7 + 3) % static_cast<std::size_t>(length + 1));
        }
        lengths[0] = 0;                       // nothing reversed
        lengths[lengths.size() - 1] = length; // all of it
        const Floats want = reference::reverse_sequence(x, c.shape, lengths, c.seq, c.batch);
        at_every_thread_count(
            want,
            [&] {
                return reverse_sequence(floats(x, c.shape), ints(lengths, {batch}), c.seq, c.batch);
            },
            "reverse_sequence " + text(c.shape) + " seq " + std::to_string(c.seq));
    }
    // Sequential against parallel on the large case.
    const Floats x = test::random_values(400 * 64 * 256, 82);
    Indices lengths(64);
    for (std::size_t j = 0; j < lengths.size(); ++j) {
        lengths[j] = static_cast<std::int64_t>(j * 6);
    }
    Floats seq(x.size()), par(x.size());
    cpu::reverse_sequence_f32_sequential(x.data(), lengths.data(), seq.data(), 1, 400, 1, 64, 256,
                                         true);
    cpu::reverse_sequence_f32_parallel(x.data(), lengths.data(), par.data(), 1, 400, 1, 64, 256,
                                       true);
    test::require(test::matches_f32(seq, par), "reverse_sequence kernels");
    // Gradient: reverse_sequence is its own inverse.
    const Indices lens{3, 1, 4};
    const Tensor xl = leaf(test::random_values(24, 83), {4, 3, 2});
    const Floats w = test::random_values(24, 84);
    test::weighted_loss(reverse_sequence(xl, ints(lens, {3})), w).backward();
    test::require(test::matches_f32(xl.grad().to_vector<float>(),
                                    reference::reverse_sequence(w, {4, 3, 2}, lens, 0, 1)),
                  "reverse_sequence gradient");
    const Tensor t = Tensor::zeros({4, 3});
    test::require_throws<std::invalid_argument>(
        [&] { (void)reverse_sequence(t, ints({1, 5, 2}, {3})); }, "length too long");
    test::require_throws<std::invalid_argument>(
        [&] { (void)reverse_sequence(t, ints({1, 2}, {2})); }, "one length per batch entry");
    test::require_throws<std::invalid_argument>(
        [&] { (void)reverse_sequence(t, ints({1, 2, 3}, {3}), 1, 1); }, "same axis twice");
}

// ---- unique -----------------------------------------------------------------------------------------

void require_unique(const UniqueResult& got, const reference::Unique& want, const Shape& shape,
                    const std::string& what) {
    test::require(test::matches_f32(got.values.to_vector<float>(), want.values), what + ": values");
    test::require(got.inverse.shape() == shape &&
                      got.inverse.to_vector<std::int64_t>() == want.inverse,
                  what + ": inverse");
    test::require(got.counts.to_vector<std::int64_t>() == want.counts, what + ": counts");
}

void test_unique() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const Floats small{3.0f, -0.0f, nan, 1.0f, 0.0f, 3.0f, nan, -2.0f};
    require_unique(unique(floats(small, {2, 4})), reference::unique(small), {2, 4}, "small");
    const UniqueResult zero = unique(floats(small, {8}));
    test::require(std::signbit(zero.values.to_vector<float>()[1]), "-0 first keeps its sign");
    require_unique(unique(floats({4.5f}, {})), reference::unique({4.5f}), {}, "scalar");
    const UniqueResult none = unique(Tensor::zeros({0, 3}));
    test::require(none.values.numel() == 0 && none.counts.numel() == 0 &&
                      none.inverse.shape() == Shape{0, 3},
                  "empty input");
    // Large inputs with many repeats (values on a grid), across several counting blocks, at every
    // thread count; and one with all values distinct.
    for (const auto& [n, grid] : std::vector<std::pair<std::int64_t, float>>{
             {300000, 64.0f}, {200003, 8192.0f}, {70000, 0.0f}}) {
        Floats x = test::random_values(n, 91, -1.0f, 1.0f);
        if (grid > 0.0f) {
            for (float& v : x) {
                v = std::round(v * grid) / grid;
            }
        }
        x[7] = nan;
        const reference::Unique want = reference::unique(x);
        for (int threads : thread_counts()) {
            cpu::set_max_threads(threads);
            require_unique(unique(floats(x, {n})), want, {n},
                           "large n=" + std::to_string(n) + " threads=" + std::to_string(threads));
        }
        // The sequential kernels on the sorted values.
        const SortResult sorted = sort(floats(x, {n}));
        const Floats sv = sorted.values.to_vector<float>();
        const Indices order = sorted.indices.to_vector<std::int64_t>();
        std::vector<std::int64_t> offsets(static_cast<std::size_t>(cpu::mask_blocks(n)) + 1);
        cpu::count_unique_f32_sequential(sv.data(), n, offsets.data());
        const auto total = static_cast<std::size_t>(offsets.back());
        Floats values(total);
        Indices inverse(static_cast<std::size_t>(n)), counts(total);
        cpu::unique_f32_sequential(sv.data(), order.data(), offsets.data(), n, values.data(),
                                   inverse.data(), counts.data());
        test::require(test::matches_f32(values, want.values) && inverse == want.inverse &&
                          counts == want.counts,
                      "unique sequential kernels n=" + std::to_string(n));
    }
    cpu::set_max_threads(all_threads);
    test::require_throws<std::invalid_argument>(
        [] { (void)unique(Tensor::zeros({3}, DType::I64)); }, "unique of I64");
}

// ---- PyTorch, TensorFlow and ONNX answers -----------------------------------------------------------

void require_torch(const Tensor& got, const std::vector<float>& want, const std::string& what) {
    test::require(test::matches_f32(got.to_vector<float>(), want), what + " vs torch");
}

void test_reference_answers() {
    const Tensor x = floats(tr::nd_x, {4, 3, 2});
    require_torch(gather_nd(x, ints(tr::nd_tuples, {5, 2})), tr::gather_nd, "gather_nd");
    require_torch(scatter_nd(x, ints(tr::nd_tuples, {5, 2}), floats(tr::nd_updates, {5, 2}), true),
                  tr::scatter_nd_add, "scatter_nd add");
    Floats distinct_updates;
    for (const std::size_t j : {0u, 1u, 3u, 4u}) {
        distinct_updates.push_back(tr::nd_updates[2 * j]);
        distinct_updates.push_back(tr::nd_updates[2 * j + 1]);
    }
    require_torch(
        scatter_nd(x, ints(tr::nd_tuples_distinct, {4, 2}), floats(distinct_updates, {4, 2})),
        tr::scatter_nd_set, "scatter_nd set");
    require_torch(
        gather_nd(floats(tr::nd_batch_x, {2, 3, 4}), ints(tr::nd_batch_tuples, {2, 2, 1}), 1),
        tr::gather_nd_batch, "gather_nd batch_dims=1");
    // as_strided and its gradient.
    const Tensor base = leaf(tr::strided_base, {11});
    const Tensor window = base.as_strided({5, 3}, {2, 1});
    require_torch(window, tr::strided_window, "as_strided window");
    test::weighted_loss(window, tr::strided_weights).backward();
    test::require_close(base.grad().to_vector<float>(), tr::strided_grad, 1e-6, 1e-6,
                        "as_strided gradient vs torch");
    // depth_to_space / space_to_depth.
    const Tensor d = floats(tr::depth_x, {2, 8, 2, 3});
    require_torch(depth_to_space(d, 2, DepthToSpaceMode::CRD), tr::pixel_shuffle, "pixel_shuffle");
    require_torch(depth_to_space(d, 2), tr::depth_to_space_dcr, "depth_to_space DCR");
    const Tensor s = floats(tr::space_x, {2, 2, 4, 6});
    require_torch(space_to_depth(s, 2, DepthToSpaceMode::CRD), tr::pixel_unshuffle,
                  "pixel_unshuffle");
    require_torch(space_to_depth(s, 2), tr::space_to_depth_dcr, "space_to_depth DCR");
    // unique.
    for (const auto& [input, shape, values, inverse, counts] :
         {std::tuple{&tr::unique_x, Shape{10}, &tr::unique_values, &tr::unique_inverse,
                     &tr::unique_counts},
          std::tuple{&tr::unique2_x, Shape{4, 6}, &tr::unique2_values, &tr::unique2_inverse,
                     &tr::unique2_counts}}) {
        const UniqueResult u = unique(Tensor::from_vector(*input, shape));
        require_torch(u.values, *values, "unique values");
        test::require(u.inverse.to_vector<std::int64_t>() == *inverse &&
                          u.counts.to_vector<std::int64_t>() == *counts,
                      "unique inverse and counts vs torch");
    }
    // TensorFlow's documented examples of space_to_batch_nd / batch_to_space_nd (NHWC).
    const Tensor one = floats({1, 2, 3, 4}, {1, 2, 2, 1});
    test::require(space_to_batch(one, {2, 2}).to_vector<float>() == Floats{1, 2, 3, 4} &&
                      space_to_batch(one, {2, 2}).shape() == Shape{4, 1, 1, 1},
                  "tf space_to_batch_nd example 1");
    Floats sixteen(16);
    for (std::size_t i = 0; i < 16; ++i) {
        sixteen[i] = static_cast<float>(i + 1);
    }
    test::require(space_to_batch(floats(sixteen, {1, 4, 4, 1}), {2, 2}).to_vector<float>() ==
                      Floats{1, 3, 9, 11, 2, 4, 10, 12, 5, 7, 13, 15, 6, 8, 14, 16},
                  "tf space_to_batch_nd example 3");
    const Tensor padded = space_to_batch(floats(sixteen, {2, 2, 4, 1}), {2, 2}, {0, 0, 2, 0});
    test::require(padded.shape() == Shape{8, 1, 3, 1} &&
                      padded.to_vector<float>() == Floats{0, 1, 3, 0, 9,  11, 0, 2, 4, 0, 10, 12,
                                                          0, 5, 7, 0, 13, 15, 0, 6, 8, 0, 14, 16},
                  "tf space_to_batch_nd example 4 (padding)");
    test::require(batch_to_space(floats({1, 2, 3, 4}, {4, 1, 1, 1}), {2, 2}).to_vector<float>() ==
                      Floats{1, 2, 3, 4},
                  "tf batch_to_space_nd example 1");
    // ONNX ReverseSequence examples: time-major (input [[0, 4, 8, 12], [1, 5, 9, 13], ...]) and
    // batch-major (input [[0, 1, 2, 3], [4, 5, 6, 7], ...]).
    Floats grid(16), transposed(16);
    for (std::size_t i = 0; i < 16; ++i) {
        grid[i] = static_cast<float>(i);
        transposed[i] = static_cast<float>(i % 4 * 4 + i / 4);
    }
    test::require(reverse_sequence(floats(transposed, {4, 4}), ints({4, 3, 2, 1}, {4}), 0, 1)
                          .to_vector<float>() ==
                      Floats{3, 6, 9, 12, 2, 5, 8, 13, 1, 4, 10, 14, 0, 7, 11, 15},
                  "onnx reverse_sequence time-major");
    test::require(
        reverse_sequence(floats(grid, {4, 4}), ints({1, 2, 3, 4}, {4}), 1, 0).to_vector<float>() ==
            Floats{0, 1, 2, 3, 5, 4, 6, 7, 10, 9, 8, 11, 15, 14, 13, 12},
        "onnx reverse_sequence batch-major");
}

} // namespace

int main() {
    int failed = 0;
    failed += test::run("registrations", test_registered);
    failed += test::run("gather_nd", test_gather_nd);
    failed += test::run("scatter_nd", test_scatter_nd);
    failed += test::run("gather_nd and scatter_nd gradients", test_nd_gradients);
    failed += test::run("as_strided", test_as_strided);
    failed += test::run("as_strided gradient", test_as_strided_gradient);
    failed += test::run("bitcast", test_bitcast);
    failed += test::run("depth_to_space and space_to_depth", test_depth_space);
    failed += test::run("space_to_batch and batch_to_space", test_space_batch);
    failed += test::run("reverse_sequence", test_reverse_sequence);
    failed += test::run("unique", test_unique);
    failed += test::run("PyTorch, TensorFlow and ONNX answers", test_reference_answers);
    return failed == 0 ? 0 : 1;
}
