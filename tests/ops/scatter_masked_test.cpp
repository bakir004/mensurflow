// Tests the writing and selecting ops of the 2026-11-20 plan, week 2: scatter and scatter_reduce,
// index_put, slice_scatter / select_scatter / diagonal_scatter, masked_select and masked_scatter,
// nonzero and hardmax. Results are compared bit for bit with the naive references in
// tests/reference/shape_indexing.hpp (they combine duplicates in the same documented order) at
// thread counts 1, 2, 3 and all, the sequential kernels are called directly on large inputs, and
// the gradients are checked against finite differences or hand-derived values. Last, PyTorch's
// answers (tests/reference/shape_indexing_torch.hpp) for these ops and for the week-1 copies.
#include "backends/cpu/ops/indexing/scatter.hpp"
#include "backends/cpu/threads.hpp"
#include "gradient_check.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/shape_indexing.hpp"
#include "reference/shape_indexing_torch.hpp"
#include "test_util.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mensurflow;
namespace cpu = mensurflow::cpu;
namespace tr = torch_reference;
using reference::Dims;
using reference::Floats;
using Indices = std::vector<std::int64_t>;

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

Tensor bools(const std::vector<std::uint8_t>& v, const Dims& shape) {
    return Tensor::from_host(v.data(), shape_of(shape), DType::Bool);
}

// Indices along `axis` with many repeats: (j * 7919 + j / 5) mod size.
Indices spread(std::int64_t n, std::int64_t size) {
    Indices out(static_cast<std::size_t>(n));
    for (std::size_t j = 0; j < out.size(); ++j) {
        out[j] = static_cast<std::int64_t>((j * 7919 + j / 5) % static_cast<std::size_t>(size));
    }
    return out;
}

// ---- scatter and scatter_reduce -----------------------------------------------------------------

struct ScatterCase {
    Dims x, index, src;
    int axis;
};

const std::vector<ScatterCase> scatter_cases = {
    {{6}, {9}, {9}, 0},
    {{3, 5}, {3, 4}, {3, 4}, 1},
    {{3, 5}, {2, 3}, {4, 4}, 1}, // index smaller than x and src
    {{4, 3}, {7, 3}, {7, 3}, 0},
    {{2, 3, 4}, {2, 5, 4}, {2, 5, 4}, 1},
    {{2, 3, 4}, {1, 2, 6}, {2, 3, 6}, 2},
    {{300, 400}, {300, 500}, {300, 500}, 1}, // many lines: parallel
    {{1000, 64}, {3000, 64}, {3000, 64}, 0}, // long axis, columns split
    {{3, 4}, {3, 0}, {3, 0}, 1},             // nothing written
};

void run_scatter_case(const ScatterCase& c, int reduce, bool include_self) {
    const Floats x = test::random_values(reference::count(c.x), 41, -3.0f, 3.0f);
    const Floats src = test::random_values(reference::count(c.src), 42, -3.0f, 3.0f);
    const Indices index = spread(reference::count(c.index), c.x[static_cast<std::size_t>(c.axis)]);
    const Floats want =
        reference::scatter(x, c.x, c.axis, index, c.index, src, c.src, reduce, include_self);
    const Tensor xt = floats(x, c.x), st = floats(src, c.src);
    const Tensor it = Tensor::from_vector(index, shape_of(c.index));
    const ScatterReduction reductions[] = {ScatterReduction::Sum,  ScatterReduction::Sum,
                                           ScatterReduction::Prod, ScatterReduction::Mean,
                                           ScatterReduction::Amax, ScatterReduction::Amin};
    for (int threads : thread_counts()) {
        cpu::set_max_threads(threads);
        const Tensor out =
            reduce == 0 ? scatter(xt, c.axis, it, st)
                        : scatter_reduce(xt, c.axis, it, st, reductions[reduce], include_self);
        test::require(test::matches_f32(out.to_vector<float>(), want),
                      "scatter reduce=" + std::to_string(reduce) +
                          " self=" + std::to_string(include_self) + " " + text(c.x) + " axis " +
                          std::to_string(c.axis) + " threads=" + std::to_string(threads));
    }
    cpu::set_max_threads(all_threads);
}

void test_scatter() {
    for (const ScatterCase& c : scatter_cases) {
        for (int reduce = 0; reduce <= 5; ++reduce) {
            for (bool include_self : {true, false}) {
                if (reduce == 0 && !include_self) {
                    continue;
                }
                run_scatter_case(c, reduce, include_self);
            }
        }
    }
    // The value overload; NaN propagation in amax.
    const Tensor x = floats({1, 2, 3, 4}, {4});
    const Tensor idx = Tensor::from_vector(Indices{3, 1}, {2});
    test::require(scatter(x, 0, idx, -1.0f).to_vector<float>() == Floats{1, -1, 3, -1},
                  "scatter value");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const Floats amax =
        scatter_reduce(x, 0, idx, floats({nan, 5}, {2}), ScatterReduction::Amax).to_vector<float>();
    test::require(amax[1] == 5.0f && std::isnan(amax[3]) && amax[0] == 1.0f, "amax with a NaN");
    // Errors.
    test::require_throws<std::invalid_argument>(
        [&] { (void)scatter(x, 0, Tensor::from_vector(Indices{4}, {1}), floats({1}, {1})); },
        "index out of range");
    test::require_throws<std::invalid_argument>(
        [&] { (void)scatter(x, 0, Tensor::from_vector(Indices{0, 1}, {2}), floats({1}, {1})); },
        "index larger than src");
    test::require_throws<std::invalid_argument>(
        [&] { (void)scatter(x, 0, Tensor::from_vector(Indices{0}, {1, 1}), floats({1}, {1, 1})); },
        "rank mismatch");
    test::require_throws<std::invalid_argument>(
        [&] { (void)scatter(x, 1, idx, floats({1, 2}, {2})); }, "axis out of range");
}

void test_scatter_gradients() {
    // scatter without duplicates is linear in x and src: finite differences are exact.
    const Dims xs{3, 5}, is{3, 2};
    const Indices index{4, 0, 2, 1, 3, 0};
    const Tensor it = Tensor::from_vector(index, shape_of(is));
    const Floats xv = test::random_values(15, 51), sv = test::random_values(6, 52);
    const Floats w = test::random_values(15, 53);
    for (int reduce : {0, 1, 3}) {
        for (bool include_self : {true, false}) {
            auto apply = [&](const Tensor& x, const Tensor& s) {
                return reduce == 0 ? scatter(x, 1, it, s)
                                   : scatter_reduce(x, 1, it, s,
                                                    reduce == 1 ? ScatterReduction::Sum
                                                                : ScatterReduction::Mean,
                                                    include_self);
            };
            const Tensor x = leaf(xv, xs), s = leaf(sv, is);
            test::weighted_loss(apply(x, s), w).backward();
            const auto num_x = test::numeric_gradient(
                [&](const Floats& v) {
                    return apply(floats(v, xs), floats(sv, is)).to_vector<float>();
                },
                xv, w, 0.25f);
            const auto num_s = test::numeric_gradient(
                [&](const Floats& v) {
                    return apply(floats(xv, xs), floats(v, is)).to_vector<float>();
                },
                sv, w, 0.25f);
            const std::string label = "scatter gradient reduce=" + std::to_string(reduce) +
                                      " self=" + std::to_string(include_self);
            test::require_close(x.grad().to_vector<float>(), num_x, 1e-5, 1e-5, label + " x");
            test::require_close(s.grad().to_vector<float>(), num_s, 1e-5, 1e-5, label + " src");
        }
    }
    // A src larger than the index gets zeros outside the region read.
    const Tensor x = leaf(xv, xs);
    const Tensor big = leaf(test::random_values(20, 54), {4, 5});
    test::weighted_loss(scatter(x, 1, it, big), w).backward();
    const Floats gs = big.grad().to_vector<float>();
    test::require(gs[2] == 0.0f && gs[15] == 0.0f && gs[0] == w[4], "src gradient region");
    // amax / amin with distinct values: the gradient goes to the winner (finite differences).
    for (const auto reduce : {ScatterReduction::Amax, ScatterReduction::Amin}) {
        const Tensor xa = leaf(xv, xs), sa = leaf(sv, is);
        test::weighted_loss(scatter_reduce(xa, 1, it, sa, reduce, true), w).backward();
        const auto num = test::numeric_gradient(
            [&](const Floats& v) {
                return scatter_reduce(floats(v, xs), 1, it, floats(sv, is), reduce, true)
                    .to_vector<float>();
            },
            xv, w, 1e-3f);
        test::require_close(xa.grad().to_vector<float>(), num, 1e-3, 1e-3, "amax/amin gradient");
    }
    // Prod is not differentiable.
    test::require_throws<std::invalid_argument>(
        [&] { (void)scatter_reduce(leaf(xv, xs), 1, it, floats(sv, is), ScatterReduction::Prod); },
        "prod with a gradient");
    (void)scatter_reduce(floats(xv, xs), 1, it, floats(sv, is), ScatterReduction::Prod);
}

// ---- index_put -------------------------------------------------------------------------------

void test_index_put() {
    // x [5, 4, 3]; indices address the first two dimensions and broadcast to [3, 2].
    const Dims xs{5, 4, 3};
    const Floats xv = test::random_values(60, 61);
    const Tensor i0 = Tensor::from_vector(Indices{0, 4, 0}, {3, 1});
    const Tensor i1 = Tensor::from_vector(Indices{1, 1}, {2});
    const Floats vv = test::random_values(3 * 2 * 3, 62);
    // Target rows (of x seen as [20, 3]) in row-major order of the batch: (0,1) (0,1) (4,1) (4,1)
    // (0,1) (0,1).
    const Indices rows{1, 1, 17, 17, 1, 1};
    for (bool accumulate : {false, true}) {
        const Floats want = reference::index_put_rows(xv, 3, rows, vv, accumulate);
        for (int threads : thread_counts()) {
            cpu::set_max_threads(threads);
            const Tensor out =
                index_put(floats(xv, xs), {i0, i1}, floats(vv, {3, 2, 3}), accumulate);
            test::require(test::matches_f32(out.to_vector<float>(), want),
                          "index_put accumulate=" + std::to_string(accumulate));
        }
    }
    cpu::set_max_threads(all_threads);
    // values broadcast: a scalar, and a row for every target.
    const Floats filled =
        index_put(floats(xv, xs), {Tensor::from_vector(Indices{2}, {1})}, floats({9.0f}, {}))
            .to_vector<float>();
    test::require(filled[24] == 9.0f && filled[35] == 9.0f && filled[23] == xv[23] &&
                      filled[36] == xv[36],
                  "index_put scalar value");
    // Large: a KV-cache-like row update, and 100000 updates of 5000 rows with repeats.
    {
        const std::int64_t rows_n = 5000, inner = 8, count = 100000;
        const Floats big = test::random_values(rows_n * inner, 63);
        const Indices target = spread(count, rows_n);
        const Floats vals = test::random_values(count * inner, 64);
        for (bool accumulate : {false, true}) {
            const Floats want = reference::index_put_rows(big, inner, target, vals, accumulate);
            for (int threads : thread_counts()) {
                cpu::set_max_threads(threads);
                const Tensor out =
                    index_put(floats(big, {rows_n, inner}), {Tensor::from_vector(target, {count})},
                              floats(vals, {count, inner}), accumulate);
                test::require(test::matches_f32(out.to_vector<float>(), want),
                              "large index_put threads=" + std::to_string(threads));
            }
            Floats seq(big.size());
            cpu::index_put_f32_sequential(big.data(), target.data(), vals.data(), seq.data(),
                                          rows_n, count, inner, accumulate);
            test::require(test::matches_f32(seq, want), "index_put sequential kernel");
        }
        const Floats cache = test::random_values(64 * 4096, 65);
        const Floats row = test::random_values(4096, 66);
        const Floats want = reference::index_put_rows(cache, 4096, {17}, row, false);
        const Tensor out =
            index_put(floats(cache, {64, 4096}), {Tensor::from_vector(Indices{17}, {1})},
                      floats(row, {1, 4096}));
        test::require(test::matches_f32(out.to_vector<float>(), want), "KV-cache row update");
    }
    cpu::set_max_threads(all_threads);
    // Gradients (no duplicates, so x is exactly zero where written; values gather the gradient).
    const Tensor x = leaf(xv, xs);
    const Tensor v = leaf(test::random_values(2 * 3, 67), {2, 3});
    const Tensor rows_i = Tensor::from_vector(Indices{3, 0}, {2});
    const Tensor cols_i = Tensor::from_vector(Indices{2, 2}, {2});
    const Floats w = test::random_values(60, 68);
    test::weighted_loss(index_put(x, {rows_i, cols_i}, v), w).backward();
    Floats gx = w;
    Floats gv(6);
    for (std::size_t k = 0; k < 3; ++k) {
        gx[(3 * 4 + 2) * 3 + k] = 0.0f;
        gx[(0 * 4 + 2) * 3 + k] = 0.0f;
        gv[k] = w[(3 * 4 + 2) * 3 + k];
        gv[3 + k] = w[(0 * 4 + 2) * 3 + k];
    }
    test::require(test::matches_f32(x.grad().to_vector<float>(), gx) &&
                      test::matches_f32(v.grad().to_vector<float>(), gv),
                  "index_put gradients");
    const Tensor xa = leaf(xv, xs);
    const Tensor scalar = leaf({2.0f}, {});
    test::weighted_loss(index_put(xa, {rows_i, cols_i}, scalar, true), w).backward();
    test::require(test::matches_f32(xa.grad().to_vector<float>(), w), "accumulate keeps x");
    test::require(std::abs(scalar.grad().item<float>() -
                           (w[42] + w[43] + w[44] + w[6] + w[7] + w[8])) < 1e-5f,
                  "broadcast value gradient sums");
    test::require_throws<std::invalid_argument>(
        [&] {
            (void)index_put(floats(xv, xs), {Tensor::from_vector(Indices{5}, {1})},
                            floats({1}, {}));
        },
        "index_put out of range");
    test::require_throws<std::invalid_argument>(
        [&] { (void)index_put(floats(xv, xs), {i0, i1}, floats({1, 2}, {2})); },
        "values that do not broadcast");
    test::require_throws<std::invalid_argument>(
        [&] { (void)index_put(floats(xv, xs), {}, floats({1}, {})); }, "no indices");
}

// ---- writes into views -------------------------------------------------------------------------

void test_view_scatters() {
    const Dims xs{4, 6};
    const Floats xv = test::random_values(24, 71);
    const Tensor x = floats(xv, xs);
    // slice_scatter: columns 1, 3, 5.
    const Floats sv = test::random_values(12, 72);
    Floats want = xv;
    for (std::size_t r = 0; r < 4; ++r) {
        for (std::size_t k = 0; k < 3; ++k) {
            want[r * 6 + 1 + 2 * k] = sv[r * 3 + k];
        }
    }
    test::require(slice_scatter(x, floats(sv, {4, 3}), 1, 1, 6, 2).to_vector<float>() == want,
                  "slice_scatter");
    // select_scatter: row -1.
    want = xv;
    for (std::size_t k = 0; k < 6; ++k) {
        want[18 + k] = sv[k];
    }
    test::require(select_scatter(x, floats(Floats(sv.begin(), sv.begin() + 6), {6}), 0, -1)
                          .to_vector<float>() == want,
                  "select_scatter");
    // diagonal_scatter: offset 2, and a diagonal matrix from a vector.
    want = xv;
    for (std::size_t i = 0; i < 4; ++i) {
        want[i * 6 + i + 2] = sv[i];
    }
    test::require(diagonal_scatter(x, floats(Floats(sv.begin(), sv.begin() + 4), {4}), 2)
                          .to_vector<float>() == want,
                  "diagonal_scatter");
    test::require(
        diagonal_scatter(Tensor::zeros({3, 3}), floats({1, 2, 3}, {3})).to_vector<float>() ==
            Floats{1, 0, 0, 0, 2, 0, 0, 0, 3},
        "diagonal matrix");
    // Views as input; large inputs at several thread counts (scatter_view's two parallel loops).
    const Floats big = test::random_values(700 * 600, 73);
    const Floats col = test::random_values(700, 74);
    Floats big_want = big;
    for (std::size_t r = 0; r < 700; ++r) {
        big_want[r * 600 + 599] = col[r];
    }
    for (int threads : thread_counts()) {
        cpu::set_max_threads(threads);
        test::require(
            test::matches_f32(select_scatter(floats(big, {700, 600}), floats(col, {700}), 1, 599)
                                  .to_vector<float>(),
                              big_want),
            "large select_scatter threads=" + std::to_string(threads));
    }
    cpu::set_max_threads(all_threads);
    const Tensor transposed = floats(xv, xs).transpose(0, 1); // [6, 4]
    Floats tw = transposed.contiguous().to_vector<float>();
    for (std::size_t k = 0; k < 4; ++k) {
        tw[2 * 4 + k] = 0.5f;
    }
    test::require(select_scatter(transposed, Tensor::full({4}, 0.5), 0, 2).to_vector<float>() == tw,
                  "select_scatter of a view");
    // Gradients.
    const Tensor xl = leaf(xv, xs);
    const Tensor src = leaf(sv, {4, 3});
    const Floats w = test::random_values(24, 75);
    test::weighted_loss(slice_scatter(xl, src, 1, 1, 6, 2), w).backward();
    Floats gx = w, gs(12);
    for (std::size_t r = 0; r < 4; ++r) {
        for (std::size_t k = 0; k < 3; ++k) {
            gx[r * 6 + 1 + 2 * k] = 0.0f;
            gs[r * 3 + k] = w[r * 6 + 1 + 2 * k];
        }
    }
    test::require(xl.grad().to_vector<float>() == gx && src.grad().to_vector<float>() == gs,
                  "slice_scatter gradients");
    const Tensor dl = leaf(xv, xs);
    const Tensor dsrc = leaf({1, 2, 3, 4}, {4});
    test::weighted_loss(diagonal_scatter(dl, dsrc), w).backward();
    test::require(dsrc.grad().to_vector<float>() == Floats{w[0], w[7], w[14], w[21]} &&
                      dl.grad().to_vector<float>()[7] == 0.0f &&
                      dl.grad().to_vector<float>()[8] == w[8],
                  "diagonal_scatter gradients");
    test::require_throws<std::invalid_argument>(
        [&] { (void)slice_scatter(x, floats(sv, {4, 3}), 1, 0, 6, 1); }, "src shape mismatch");
    test::require_throws<std::invalid_argument>(
        [&] { (void)select_scatter(x, floats(sv, {12}), 0, 1); }, "select src shape");
}

// ---- masks and nonzero -----------------------------------------------------------------------

std::vector<std::uint8_t> pattern(std::int64_t n, int seed) {
    std::vector<std::uint8_t> m(static_cast<std::size_t>(n));
    const Floats r = test::random_values(n, static_cast<std::uint32_t>(seed), 0.0f, 1.0f);
    for (std::size_t i = 0; i < m.size(); ++i) {
        m[i] = r[i] < 0.3f ? 1 : 0;
    }
    return m;
}

void test_masks() {
    for (const Dims& shape :
         std::vector<Dims>{{7}, {3, 4}, {2, 3, 5}, {0, 3}, {300000}, {5, 70001}}) {
        const std::int64_t n = reference::count(shape);
        const Floats x = test::random_values(n, 81);
        const auto mask = pattern(n, 82);
        const Floats want = reference::masked_select(x, mask);
        std::int64_t selected = static_cast<std::int64_t>(want.size());
        const Floats source = test::random_values(selected + 3, 83);
        const Floats want_scatter = reference::masked_scatter(x, mask, source);
        for (int threads : thread_counts()) {
            cpu::set_max_threads(threads);
            const Tensor sel = masked_select(floats(x, shape), bools(mask, shape));
            test::require(sel.shape() == Shape{selected} &&
                              test::matches_f32(sel.to_vector<float>(), want),
                          "masked_select " + text(shape) + " threads=" + std::to_string(threads));
            const Tensor sc = masked_scatter(floats(x, shape), bools(mask, shape),
                                             floats(source, {selected + 3}));
            test::require(test::matches_f32(sc.to_vector<float>(), want_scatter),
                          "masked_scatter " + text(shape) + " threads=" + std::to_string(threads));
        }
        if (n > 0) {
            std::vector<std::int64_t> offsets(static_cast<std::size_t>(cpu::mask_blocks(n)) + 1);
            cpu::count_selected_u8_sequential(mask.data(), n, offsets.data());
            Floats seq(static_cast<std::size_t>(offsets.back()));
            cpu::masked_select_f32_sequential(x.data(), mask.data(), offsets.data(), seq.data(), n);
            test::require(offsets.back() == selected && test::matches_f32(seq, want),
                          "masked_select sequential kernels");
        }
    }
    cpu::set_max_threads(all_threads);
    // A broadcast mask: one row mask for every row.
    const Tensor x = floats({1, 2, 3, 4, 5, 6}, {2, 3});
    const Tensor row = bools({1, 0, 1}, {3});
    test::require(masked_select(x, row).to_vector<float>() == Floats{1, 3, 4, 6}, "broadcast mask");
    test::require(masked_scatter(x, row, floats({9, 8, 7, 6}, {2, 2})).to_vector<float>() ==
                      Floats{9, 2, 8, 7, 5, 6},
                  "masked_scatter with a broadcast mask and a 2-d source");
    test::require_throws<std::invalid_argument>(
        [&] { (void)masked_scatter(x, row, floats({1, 2, 3}, {3})); }, "source too small");
    test::require_throws<std::invalid_argument>(
        [&] { (void)masked_select(x, Tensor::zeros({2, 3}, DType::U8)); }, "mask must be Bool");
    // Gradients: masked_select scatters back (and sums over the broadcast mask rows);
    // masked_scatter sends the selected gradient to source and the rest to x.
    const Tensor xl = leaf({1, 2, 3, 4, 5, 6}, {2, 3});
    test::weighted_loss(masked_select(xl, row), Floats{1, 2, 3, 4}).backward();
    test::require(xl.grad().to_vector<float>() == Floats{1, 0, 2, 3, 0, 4},
                  "masked_select gradient");
    const Tensor xs = leaf({1, 2, 3, 4, 5, 6}, {2, 3});
    const Tensor src = leaf({9, 8, 7, 6, 5}, {5});
    test::weighted_loss(masked_scatter(xs, row, src), Floats{1, 2, 3, 4, 5, 6}).backward();
    test::require(xs.grad().to_vector<float>() == Floats{0, 2, 0, 0, 5, 0} &&
                      src.grad().to_vector<float>() == Floats{1, 3, 4, 6, 0},
                  "masked_scatter gradients");
}

void test_nonzero() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const Floats small{0.0f, 1.0f, -0.0f, nan, 0.0f, -2.0f};
    test::require(nonzero(floats(small, {2, 3})).to_vector<std::int64_t>() ==
                      Indices{0, 1, 1, 0, 1, 2},
                  "nonzero with NaN and -0");
    test::require(nonzero(floats(small, {2, 3})).shape() == Shape{3, 2}, "nonzero shape");
    test::require(nonzero(bools({0, 1, 1, 0}, {4})).to_vector<std::int64_t>() == Indices{1, 2},
                  "nonzero of a Bool mask");
    test::require(nonzero(floats({3.0f}, {})).shape() == Shape{1, 0},
                  "nonzero of a nonzero scalar");
    test::require(nonzero(floats({0.0f}, {})).shape() == Shape{0, 0}, "nonzero of a zero scalar");
    test::require(nonzero(Tensor::zeros({0, 4})).shape() == Shape{0, 2}, "nonzero of nothing");
    for (const Dims& shape : std::vector<Dims>{{300001}, {7, 300, 61}}) {
        const std::int64_t n = reference::count(shape);
        Floats x = test::random_values(n, 91);
        for (float& v : x) {
            v = v < -0.5f ? v : 0.0f;
        }
        const Indices want = reference::nonzero(x, shape);
        for (int threads : thread_counts()) {
            cpu::set_max_threads(threads);
            test::require(nonzero(floats(x, shape)).to_vector<std::int64_t>() == want,
                          "large nonzero threads=" + std::to_string(threads));
        }
    }
    cpu::set_max_threads(all_threads);
    test::require_throws<std::invalid_argument>(
        [] { (void)nonzero(Tensor::zeros({3}, DType::I64)); }, "nonzero of I64");
}

void test_hardmax() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const Floats x{1, 3, 3, 2, nan, 5, nan, 0, -1, -1, -1, -1};
    test::require(hardmax(floats(x, {3, 4})).to_vector<float>() ==
                      Floats{0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0},
                  "hardmax ties and NaN");
    test::require(hardmax(floats(x, {3, 4}), 0).to_vector<float>() ==
                      reference::hardmax(x, {3, 4}, 0),
                  "hardmax axis 0");
    for (const auto& [shape, axis] : std::vector<std::pair<Dims, int>>{{{2, 3, 4}, 1},
                                                                       {{2, 3, 4}, 2},
                                                                       {{2, 3, 4}, 0},
                                                                       {{1000, 300}, 1},
                                                                       {{300, 1000}, 0},
                                                                       {{8, 200, 300}, 1}}) {
        const Floats v = test::random_values(reference::count(shape), 92);
        const Floats want = reference::hardmax(v, shape, axis);
        for (int threads : thread_counts()) {
            cpu::set_max_threads(threads);
            test::require(
                test::matches_f32(hardmax(floats(v, shape), axis).to_vector<float>(), want),
                "hardmax " + text(shape) + " axis " + std::to_string(axis));
        }
    }
    cpu::set_max_threads(all_threads);
    test::require_throws<std::invalid_argument>([] { (void)hardmax(Tensor::zeros({3, 0})); },
                                                "hardmax of an empty axis");
}

// The remaining sequential kernels on large inputs, against the parallel ones.
void test_sequential_kernels() {
    const Dims xs{500, 300}, is{500, 400};
    const Floats x = test::random_values(150000, 95), src = test::random_values(200000, 96);
    const Indices index = spread(200000, 300);
    cpu::ScatterShape s;
    s.ndim = 2;
    s.axis = 1;
    s.index_shape = is.data();
    s.out_shape = xs.data();
    s.src_shape = is.data();
    for (const auto reduce : {cpu::ScatterReduce::Assign, cpu::ScatterReduce::Sum,
                              cpu::ScatterReduce::Mean, cpu::ScatterReduce::Amax}) {
        Floats seq(x.size()), par(x.size());
        cpu::scatter_f32_sequential(x.data(), index.data(), src.data(), seq.data(), s, reduce,
                                    false);
        cpu::scatter_f32_parallel(x.data(), index.data(), src.data(), par.data(), s, reduce, false);
        test::require(test::matches_f32(seq, par), "scatter kernels");
    }
    const Indices rows = spread(100000, 1000);
    const Floats g = test::random_values(100000 * 16, 97);
    Floats seq(16000), par(16000);
    cpu::index_add_f32_sequential(g.data(), rows.data(), seq.data(), 1, 1000, 100000, 16);
    cpu::index_add_f32_parallel(g.data(), rows.data(), par.data(), 1, 1000, 100000, 16);
    test::require(test::matches_f32(seq, par), "index_add kernels");
    Floats hs(150000), hp(150000);
    cpu::hardmax_f32_sequential(x.data(), hs.data(), 500, 300, 1);
    cpu::hardmax_f32_parallel(x.data(), hp.data(), 500, 300, 1);
    test::require(test::matches_f32(hs, hp), "hardmax kernels");
}

// ---- PyTorch known answers ---------------------------------------------------------------------

void require_torch(const Tensor& got, const std::vector<float>& want, const std::string& what,
                   double tolerance = 0.0) {
    test::require_close(got.to_vector<float>(), want, tolerance, tolerance, what + " vs torch");
}

void test_torch_answers() {
    const Tensor x = floats(tr::x234, {2, 3, 4});
    require_torch(pad(x, {2, 3, 1, 2}, PadMode::Reflect), tr::pad_reflect, "reflect pad");
    require_torch(pad(x, {3, 1, 0, 2}, PadMode::Replicate), tr::pad_replicate, "replicate pad");
    require_torch(roll(x, {1, -2}, {0, 2}), tr::roll_1_m2, "roll");
    require_torch(roll(x, {5}), tr::roll_flat_5, "flat roll");
    require_torch(repeat(x, {2, 1, 1, 2}), tr::repeat_2_1_1_2, "repeat");
    require_torch(flip(x, {0, 2}), tr::flip_0_2, "flip");
    require_torch(tril(x, -1), tr::tril_m1, "tril");
    require_torch(triu(x, 1), tr::triu_1, "triu");
    require_torch(x.diagonal(1, 0, 2), tr::diagonal_1_0_2, "diagonal(1, 0, 2)");
    require_torch(x.diagonal(-1, 1, 2), tr::diagonal_m1_1_2, "diagonal(-1, 1, 2)");

    const Tensor base = floats(tr::scatter_x, {3, 5});
    const Tensor src = floats(tr::scatter_src, {3, 4});
    const Tensor index = Tensor::from_vector(tr::scatter_index, {3, 4});
    const std::pair<ScatterReduction, const std::vector<float>*> answers[][2] = {
        {{ScatterReduction::Sum, &tr::scatter_reduce_sum_self},
         {ScatterReduction::Sum, &tr::scatter_reduce_sum_noself}},
        {{ScatterReduction::Prod, &tr::scatter_reduce_prod_self},
         {ScatterReduction::Prod, &tr::scatter_reduce_prod_noself}},
        {{ScatterReduction::Mean, &tr::scatter_reduce_mean_self},
         {ScatterReduction::Mean, &tr::scatter_reduce_mean_noself}},
        {{ScatterReduction::Amax, &tr::scatter_reduce_amax_self},
         {ScatterReduction::Amax, &tr::scatter_reduce_amax_noself}},
        {{ScatterReduction::Amin, &tr::scatter_reduce_amin_self},
         {ScatterReduction::Amin, &tr::scatter_reduce_amin_noself}},
    };
    for (const auto& pair : answers) {
        for (int k = 0; k < 2; ++k) {
            require_torch(scatter_reduce(base, 1, index, src, pair[k].first, k == 0),
                          *pair[k].second,
                          "scatter_reduce " + std::to_string(static_cast<int>(pair[k].first)) +
                              (k == 0 ? " self" : " noself"),
                          1e-6);
        }
    }
    // Gradients: amax with a tie between x and src (split in halves), mean without self.
    {
        const Tensor tx = leaf(tr::amax_tie_x, {3, 5});
        const Tensor ts = leaf(tr::amax_tie_src, {3, 4});
        test::weighted_loss(scatter_reduce(tx, 1, index, ts, ScatterReduction::Amax, true),
                            tr::amax_tie_weights)
            .backward();
        require_torch(tx.grad(), tr::amax_tie_grad_x, "amax gradient x", 1e-6);
        require_torch(ts.grad(), tr::amax_tie_grad_src, "amax gradient src", 1e-6);
        const Tensor mx = leaf(tr::amax_tie_x, {3, 5});
        const Tensor ms = leaf(tr::amax_tie_src, {3, 4});
        test::weighted_loss(scatter_reduce(mx, 1, index, ms, ScatterReduction::Mean, false),
                            tr::amax_tie_weights)
            .backward();
        require_torch(mx.grad(), tr::mean_noself_grad_x, "mean gradient x", 1e-6);
        require_torch(ms.grad(), tr::mean_noself_grad_src, "mean gradient src", 1e-6);
    }
    require_torch(index_put(floats(tr::index_put_x, {4, 3, 2}),
                            {Tensor::from_vector(tr::index_put_i0, {3, 1}),
                             Tensor::from_vector(tr::index_put_i1, {2})},
                            floats(tr::index_put_values, {3, 2, 2}), true),
                  tr::index_put_accumulate, "index_put accumulate", 1e-6);
    std::vector<std::uint8_t> mask;
    for (const std::int64_t bit : tr::mask_bits) {
        mask.push_back(static_cast<std::uint8_t>(bit));
    }
    const Tensor mt = bools(mask, {3, 4});
    require_torch(masked_select(floats(tr::mask_x, {3, 4}), mt), tr::masked_select,
                  "masked_select");
    require_torch(masked_scatter(floats(tr::mask_x, {3, 4}), mt, floats(tr::masked_source, {10})),
                  tr::masked_scatter, "masked_scatter");
    test::require(nonzero(floats(tr::nonzero_x, {2, 3})).to_vector<std::int64_t>() == tr::nonzero,
                  "nonzero vs torch");
}

} // namespace

int main() {
    int failed = 0;
    failed += test::run("scatter and scatter_reduce", test_scatter);
    failed += test::run("scatter gradients", test_scatter_gradients);
    failed += test::run("index_put", test_index_put);
    failed += test::run("slice, select and diagonal scatter", test_view_scatters);
    failed += test::run("masked_select and masked_scatter", test_masks);
    failed += test::run("nonzero", test_nonzero);
    failed += test::run("hardmax", test_hardmax);
    failed += test::run("sequential kernels", test_sequential_kernels);
    failed += test::run("PyTorch answers", test_torch_answers);
    return failed == 0 ? 0 : 1;
}
