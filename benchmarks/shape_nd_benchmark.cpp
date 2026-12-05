// The shape, indexing and activation-backward ops of the 2026-12-01 plan (Vedad's row).
//   sequential  the op on one thread (its parallel_for then runs the whole range on the calling
//               thread: the same loop body as the *_sequential kernel, bit for bit).
//   parallel    the same op on N threads. Its result is checked byte for byte against the
//               sequential one first: every target is owned by one task, so the bits never depend
//               on N.
// Every op is timed through its public API, which allocates its result, the way the PyTorch side
// (benchmarks/reference/shape_nd.py) calls torch's allocating ops; the shapes and inputs are the
// same. The first call of each case is checked against a naive reference
// (tests/reference/shape_nd.hpp) on a part of the output before anything is timed.
//
// Rate is GB/s of bytes the op must move: inputs read once and outputs written once (indices count
// 8 bytes each). "vs seq" divides the sequential median time by this row's.
//
// "as_strided gradient kernel" times the kernel of the as_strided node alone (internal, no torch
// row), next to the full autograd pass that both sides time.
//
//   shape_nd_benchmark [group]   group: nd, strided, bitcast, space, sequence, unique, activation
//                                (default all)
#include "bench.hpp"

#include "backends/cpu/threads.hpp"
#include "core/autograd.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/shape_nd.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cpu = mensurflow::cpu;
namespace mf = mensurflow;

namespace {

using Floats = std::vector<float>;
using Indices = std::vector<std::int64_t>;

// Values in [-4, 4), the same formula as the PyTorch script (and shape_indexing_benchmark).
Floats values(std::int64_t n, int seed) {
    Floats v(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<float>(
                   static_cast<int>((i * 37 + static_cast<std::size_t>(seed) * 101) % 97) - 48) /
               12.0f;
    }
    return v;
}

// Indices with repeats, the same formula as the PyTorch script.
Indices spread(std::int64_t n, std::int64_t size) {
    Indices out(static_cast<std::size_t>(n));
    for (std::size_t j = 0; j < out.size(); ++j) {
        out[j] = static_cast<std::int64_t>((j * 7919 + j / 5) % static_cast<std::size_t>(size));
    }
    return out;
}

std::vector<std::uint8_t> bytes_of(const mf::Tensor& t) {
    std::vector<std::uint8_t> out(t.nbytes());
    t.copy_to_host(out.data());
    return out;
}

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::runtime_error("reference check failed: " + what);
    }
}

// The first `count` floats of t, compared bit for bit with want's.
void require_prefix(const mf::Tensor& t, const Floats& want, std::size_t count,
                    const std::string& what) {
    const Floats got = t.to_vector<float>();
    require(got.size() >= count && want.size() >= count &&
                std::memcmp(got.data(), want.data(), count * sizeof(float)) == 0,
            what);
}

// Sequential row, then one parallel row per thread count, each checked byte for byte against the
// sequential result. `check` runs once on the sequential result.
void sweep(bench::Table& table, const bench::Config& config, const std::string& label,
           const std::vector<int>& thread_counts, double work,
           const std::function<mf::Tensor()>& run,
           const std::function<void(const mf::Tensor&)>& check = {}) {
    mf::Tensor out;
    auto observe = [&] { return out.defined() ? static_cast<double>(out.numel()) : 0.0; };
    cpu::set_max_threads(1);
    out = run();
    if (check) {
        check(out);
    }
    const auto expected = bytes_of(out);
    const bench::Sample sequential = bench::measure(config, [&] { out = run(); }, observe);
    table.row(label, "sequential", "1", sequential, work, &sequential);
    for (const int threads : thread_counts) {
        if (threads == 1) {
            continue;
        }
        cpu::set_max_threads(threads);
        out = run();
        if (bytes_of(out) != expected) {
            throw std::runtime_error(label + ": threads=" + std::to_string(threads) +
                                     " differs from the sequential result");
        }
        const bench::Sample parallel = bench::measure(config, [&] { out = run(); }, observe);
        table.row(label, "parallel", std::to_string(threads), parallel, work, &sequential);
    }
    cpu::set_max_threads(1);
    table.blank();
}

// ---- gather_nd / scatter_nd ----------------------------------------------------------------------

void nd(bench::Table& table, const bench::Config& config, const std::vector<int>& threads) {
    // An embedding-like table: 400000 one-index tuples into 100000 rows of 64.
    const std::int64_t rows = 100000, width = 64, count = 400000;
    const Floats xv = values(rows * width, 1);
    const mf::Tensor x = mf::Tensor::from_vector(xv, {rows, width});
    const Indices idx = spread(count, rows);
    const mf::Tensor tuples = mf::Tensor::from_vector(idx, {count, 1});
    const mf::Tensor updates = mf::Tensor::from_vector(values(count * width, 2), {count, width});
    table.section("gather_nd [input, tuples]");
    sweep(
        table, config, "100000x64/400000x1", threads,
        4.0 * static_cast<double>(2 * count * width) + 8.0 * count,
        [&] { return mf::gather_nd(x, tuples); },
        [&](const mf::Tensor& out) {
            const Indices first(idx.begin(), idx.begin() + 100);
            require_prefix(out, reference::gather_nd(xv, {rows, width}, first, {100, 1}, 0),
                           100 * width, "gather_nd");
        });
    // Two-index tuples into a [64, 512, 128] tensor (rows of 128).
    const mf::Tensor cube = mf::Tensor::from_vector(values(64 * 512 * 128, 3), {64, 512, 128});
    Indices pairs;
    for (std::int64_t j = 0; j < 32768; ++j) {
        pairs.push_back((j * 7919) % 64);
        pairs.push_back((j * 31 + j / 7) % 512);
    }
    const mf::Tensor pair_tuples = mf::Tensor::from_vector(pairs, {32768, 2});
    sweep(table, config, "64x512x128/32768x2", threads, 4.0 * 2 * 32768 * 128 + 16.0 * 32768,
          [&] { return mf::gather_nd(cube, pair_tuples); });

    const double scatter_bytes =
        4.0 * static_cast<double>(2 * rows * width + count * width) + 8.0 * count;
    table.section("scatter_nd [input, tuples, accumulate]");
    sweep(table, config, "100000x64/400000x1/set", threads, scatter_bytes,
          [&] { return mf::scatter_nd(x, tuples, updates, false); });
    sweep(table, config, "100000x64/400000x1/add", threads, scatter_bytes,
          [&] { return mf::scatter_nd(x, tuples, updates, true); });
}

// ---- as_strided --------------------------------------------------------------------------------

void strided(bench::Table& table, const bench::Config& config, const std::vector<int>& threads) {
    // Sliding windows of 64 with step 32 over 8M values (an unfold), packed by contiguous().
    const std::int64_t n = 1 << 23, size = 64, step = 32;
    const std::int64_t windows = (n - size) / step + 1;
    const Floats base = values(n, 4);
    const mf::Tensor x = mf::Tensor::from_vector(base, {n});
    table.section("as_strided + contiguous [n, window/step]");
    sweep(
        table, config, "8388608/64s32", threads, 4.0 * 2 * static_cast<double>(windows * size),
        [&] { return x.as_strided({windows, size}, {step, 1}).contiguous(); },
        [&](const mf::Tensor& out) {
            require_prefix(out, reference::as_strided(base, {100, size}, {step, 1}, 0), 100 * size,
                           "as_strided");
        });
    // The gradient of the same windows (overlapping: each element is read twice): autograd on both
    // sides, loss = sum(view * w); the kernel is strided_add's grouping path.
    const mf::Tensor w = mf::Tensor::from_vector(values(windows * size, 5), {windows, size});
    table.section("as_strided backward [n, window/step]");
    sweep(table, config, "8388608/64s32", threads,
          4.0 * static_cast<double>(2 * windows * size + n), [&] {
              mf::Tensor leaf = mf::Tensor::from_vector(base, {n});
              leaf.set_requires_grad();
              mf::sum(mf::mul(leaf.as_strided({windows, size}, {step, 1}), w)).backward();
              return leaf.grad();
          });
    // The gradient kernel alone (what the node runs after the multiplication's backward): no torch
    // row, torch has no public call for it.
    table.section("as_strided gradient kernel [n, window/step]");
    sweep(table, config, "8388608/64s32", threads, 4.0 * static_cast<double>(windows * size + n),
          [&] { return mf::detail::autograd::strided_gradient(w, n, 0, {step, 1}); });
}

// ---- bitcast -----------------------------------------------------------------------------------

void bitcast(bench::Table& table, const bench::Config& config, const std::vector<int>& threads) {
    const std::int64_t n = 1 << 24;
    const mf::Tensor x = mf::Tensor::from_vector(values(n, 6), {n});
    table.section("bitcast [n, dtypes]");
    sweep(
        table, config, "16777216/f32-i32", threads, 8.0 * static_cast<double>(n),
        [&] { return mf::bitcast(x, mf::DType::I32); },
        [&](const mf::Tensor& out) { require(bytes_of(out) == bytes_of(x), "bitcast bits"); });
}

// ---- depth / space / batch ---------------------------------------------------------------------

void space(bench::Table& table, const bench::Config& config, const std::vector<int>& threads) {
    // A super-resolution head: [8, 256, 64, 64] -> [8, 64, 128, 128] and back.
    const mf::Shape deep{8, 256, 64, 64};
    const std::int64_t total = 8 * 256 * 64 * 64;
    const Floats dv = values(total, 7);
    const mf::Tensor d = mf::Tensor::from_vector(dv, deep);
    const mf::Tensor s = mf::Tensor::from_vector(values(total, 8), {8, 64, 128, 128});
    const double bytes = 8.0 * static_cast<double>(total);
    for (const auto mode : {mf::DepthToSpaceMode::CRD, mf::DepthToSpaceMode::DCR}) {
        const std::string name = mode == mf::DepthToSpaceMode::CRD ? "crd" : "dcr";
        table.section("depth_to_space_" + name + " [shape, block]");
        sweep(
            table, config, "8x256x64x64/2", threads, bytes,
            [&] { return mf::depth_to_space(d, 2, mode); },
            [&](const mf::Tensor& out) {
                const Floats small(dv.begin(), dv.begin() + 256 * 64 * 64);
                require_prefix(out,
                               reference::depth_to_space(small, {1, 256, 64, 64}, 2,
                                                         mode == mf::DepthToSpaceMode::CRD),
                               256 * 64 * 64, "depth_to_space " + name);
            });
        table.section("space_to_depth_" + name + " [shape, block]");
        sweep(table, config, "8x64x128x128/2", threads, bytes,
              [&] { return mf::space_to_depth(s, 2, mode); });
    }
    // Dilated-convolution layout changes, NCHW (spatial_axis 2) and NHWC with padding.
    const mf::Tensor act =
        mf::Tensor::from_vector(values(8 * 64 * 112 * 112, 9), {8, 64, 112, 112});
    const double act_bytes = 8.0 * 8 * 64 * 112 * 112;
    table.section("space_to_batch [shape, block, layout]");
    sweep(table, config, "8x64x112x112/2x2/nchw", threads, act_bytes,
          [&] { return mf::space_to_batch(act, {2, 2}, {}, 2); });
    const mf::Tensor nhwc =
        mf::Tensor::from_vector(values(8 * 112 * 112 * 64, 10), {8, 112, 112, 64});
    sweep(table, config, "8x112x112x64/2x2p1/nhwc", threads,
          4.0 * (8.0 * 112 * 112 * 64 + 32.0 * 57 * 57 * 64),
          [&] { return mf::space_to_batch(nhwc, {2, 2}, {1, 1, 1, 1}, 1); });
    const mf::Tensor blocked =
        mf::Tensor::from_vector(values(32 * 64 * 56 * 56, 11), {32, 64, 56, 56});
    table.section("batch_to_space [shape, block, layout]");
    sweep(table, config, "32x64x56x56/2x2/nchw", threads, act_bytes,
          [&] { return mf::batch_to_space(blocked, {2, 2}, {}, 2); });
}

// ---- reverse_sequence --------------------------------------------------------------------------

void sequence(bench::Table& table, const bench::Config& config, const std::vector<int>& threads) {
    // A padded batch read backwards by a bidirectional RNN: [T 512, B 64, F 256], time-major.
    const std::int64_t t = 512, b = 64, f = 256;
    const Floats xv = values(t * b * f, 12);
    const mf::Tensor x = mf::Tensor::from_vector(xv, {t, b, f});
    Indices lengths(static_cast<std::size_t>(b));
    for (std::size_t j = 0; j < lengths.size(); ++j) {
        lengths[j] = static_cast<std::int64_t>(t - static_cast<std::int64_t>(j) * 7);
    }
    const mf::Tensor lens = mf::Tensor::from_vector(lengths, {b});
    table.section("reverse_sequence [shape, layout]");
    sweep(
        table, config, "512x64x256/tbf", threads, 8.0 * static_cast<double>(t * b * f),
        [&] { return mf::reverse_sequence(x, lens, 0, 1); },
        [&](const mf::Tensor& out) {
            require_prefix(out, reference::reverse_sequence(xv, {t, b, f}, lengths, 0, 1),
                           static_cast<std::size_t>(4 * b * f), "reverse_sequence");
        });
    // Batch-major [B 64, T 512, F 256].
    const mf::Tensor xb = mf::Tensor::from_vector(values(t * b * f, 13), {b, t, f});
    sweep(table, config, "64x512x256/btf", threads, 8.0 * static_cast<double>(t * b * f),
          [&] { return mf::reverse_sequence(xb, lens, 1, 0); });
}

// ---- unique ------------------------------------------------------------------------------------

void unique(bench::Table& table, const bench::Config& config, const std::vector<int>& threads) {
    table.section("unique [n, distinct]");
    for (const auto& [n, distinct] :
         std::vector<std::pair<std::int64_t, std::int64_t>>{{1 << 20, 1000}, {1 << 24, 65536}}) {
        // value = (i * 7919 mod distinct) / 16: `distinct` values in shuffled order.
        Floats xv(static_cast<std::size_t>(n));
        for (std::size_t i = 0; i < xv.size(); ++i) {
            xv[i] = static_cast<float>((i * 7919) % static_cast<std::size_t>(distinct)) / 16.0f;
        }
        const mf::Tensor x = mf::Tensor::from_vector(xv, {n});
        // Read x, write the inverse (8 bytes each), the values (4) and the counts (8).
        const double bytes = 12.0 * static_cast<double>(n) + 12.0 * static_cast<double>(distinct);
        // The inverse indices are what the sweep compares across thread counts (the values and
        // counts follow from them); all three are checked against the reference once.
        sweep(
            table, config, std::to_string(n) + "/" + std::to_string(distinct), threads, bytes,
            [&] { return mf::unique(x).inverse; },
            [&](const mf::Tensor& inverse) {
                const reference::Unique want = reference::unique(xv);
                const mf::UniqueResult got = mf::unique(x);
                require(inverse.to_vector<std::int64_t>() == want.inverse &&
                            got.values.to_vector<float>() == want.values &&
                            got.counts.to_vector<std::int64_t>() == want.counts,
                        "unique");
            });
    }
}

// ---- activation backward -------------------------------------------------------------------------

void activation(bench::Table& table, const bench::Config& config, const std::vector<int>& threads) {
    const std::int64_t n = 1 << 24;
    const mf::Tensor x = mf::Tensor::from_vector(values(n, 14), {n});
    const mf::Tensor g = mf::Tensor::from_vector(values(n, 15), {n});
    const double bytes = 12.0 * static_cast<double>(n);
    table.section("leaky_relu_backward [n]");
    sweep(table, config, "16777216", threads, bytes,
          [&] { return mf::leaky_relu_backward(x, g, 0.01f); });
    table.section("elu_backward [n]");
    sweep(table, config, "16777216", threads, bytes, [&] { return mf::elu_backward(x, g, 1.0f); });
    table.section("softplus_backward [n]");
    sweep(table, config, "16777216", threads, bytes,
          [&] { return mf::softplus_backward(x, g, 1.0f, 20.0f); });
}

} // namespace

int main(int argc, char** argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    const int initial_threads = cpu::max_threads();
    auto wanted = [&](const char* group) { return only.empty() || only == group; };
    const bench::Config config;
    const std::vector<int> thread_counts = bench::thread_counts(cpu::max_threads());
    bench::print_header("CPU shape, indexing and activation-backward ops of the 2026-12-01 plan, "
                        "float32",
                        config,
                        {"sequential = one thread; parallel = the same op on N threads, checked "
                         "byte for byte against it",
                         "timed through the public API (results allocated), like the torch side",
                         "rate is GB/s of bytes moved (inputs read once, outputs written once)"});
    bench::Table table("GB/s", 1e9, "vs seq", "");
    try {
        if (wanted("nd"))
            nd(table, config, thread_counts);
        if (wanted("strided"))
            strided(table, config, thread_counts);
        if (wanted("bitcast"))
            bitcast(table, config, thread_counts);
        if (wanted("space"))
            space(table, config, thread_counts);
        if (wanted("sequence"))
            sequence(table, config, thread_counts);
        if (wanted("unique"))
            unique(table, config, thread_counts);
        if (wanted("activation"))
            activation(table, config, thread_counts);
    } catch (const std::exception& e) {
        std::fflush(stdout);
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
    cpu::set_max_threads(initial_threads);
    return 0;
}
