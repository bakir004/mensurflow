// Tests the shape and indexing ops of the 2026-11-20 plan, week 1: the squeeze / select / diagonal
// views, stack and unstack, arange, repeat, flip, roll, tril / triu, reflect and replicate padding,
// sum_to_shape and the gather / index_select backward passes.
//
// Copies are compared bit for bit with the naive references in tests/reference/shape_indexing.hpp,
// at thread counts 1, 2, 3 and all, with sizes around the parallel grain; the sequential and
// parallel kernels are also called directly. Gradients of the copy ops are checked against the
// exact adjoint built from the reference (each input element's weight is the sum of the output
// weights of the elements that copy it), which also covers repeated copies (reflect padding,
// repeat).
#include "backends/cpu/ops/movement/shape.hpp"
#include "backends/cpu/threads.hpp"
#include "gradient_check.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/shape_indexing.hpp"
#include "test_util.hpp"

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mensurflow;
namespace cpu = mensurflow::cpu;
using reference::Dims;
using reference::Floats;

namespace {

const int all_threads = cpu::max_threads();

std::vector<int> thread_counts() { return {1, 2, 3, all_threads}; }

std::string text(const Dims& d) { return to_string(Shape(d.begin(), d.end())); }

Floats iota(std::int64_t n, float start = 1.0f) {
    Floats v(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = start + static_cast<float>(i);
    }
    return v;
}

Tensor leaf(const Floats& values, const Dims& shape) {
    Tensor t = Tensor::from_vector(values, Shape(shape.begin(), shape.end()));
    t.set_requires_grad();
    return t;
}

// The gradient of sum(f(x) * w) for a linear copy f, exactly: input element i receives the sum of
// w over the output elements that copy it, found by running the reference on basis vectors.
std::vector<double> adjoint(const std::function<Floats(const Floats&)>& f, std::int64_t n,
                            const Floats& w) {
    std::vector<double> grad(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        Floats e(static_cast<std::size_t>(n), 0.0f);
        e[static_cast<std::size_t>(i)] = 1.0f;
        const Floats out = f(e);
        for (std::size_t j = 0; j < out.size(); ++j) {
            grad[static_cast<std::size_t>(i)] += static_cast<double>(out[j]) * w[j];
        }
    }
    return grad;
}

// Runs `op` on x (as a leaf), checks the forward against `ref` bit for bit at every thread count,
// then the gradient of sum(op(x) * w) against the exact adjoint of `ref`.
void check_copy_op(const std::string& label, const Dims& shape,
                   const std::function<Tensor(const Tensor&)>& op,
                   const std::function<Floats(const Floats&)>& ref, bool check_gradient = true) {
    const std::int64_t n = reference::count(shape);
    const Floats x = test::random_values(n, 11, -4.0f, 4.0f);
    const Floats want = ref(x);
    for (int threads : thread_counts()) {
        cpu::set_max_threads(threads);
        const Tensor out = op(Tensor::from_vector(x, Shape(shape.begin(), shape.end())));
        test::require(test::matches_f32(out.to_vector<float>(), want),
                      label + " forward " + text(shape) + " threads=" + std::to_string(threads));
    }
    cpu::set_max_threads(all_threads);
    if (!check_gradient || n > 400) {
        return;
    }
    const Tensor input = leaf(x, shape);
    const Tensor out = op(input);
    if (out.numel() == 0) {
        return; // ops on empty tensors record no graph (mul returns early), so nothing to check
    }
    const Floats w = test::random_values(out.numel(), 12);
    test::weighted_loss(out, w).backward();
    test::require_close(input.grad().to_vector<float>(), adjoint(ref, n, w), 1e-6, 1e-6,
                        label + " gradient " + text(shape));
}

// ---- views -------------------------------------------------------------------------------------

void test_squeeze() {
    const Tensor x = Tensor::from_vector(iota(6), {1, 3, 1, 2});
    test::require(x.squeeze(0).shape() == Shape{3, 1, 2}, "squeeze(0)");
    test::require(x.squeeze(-2).shape() == Shape{1, 3, 2}, "squeeze(-2)");
    test::require(x.squeeze(1).shape() == Shape{1, 3, 1, 2}, "squeeze of a size-3 dimension");
    test::require(x.squeeze().shape() == Shape{3, 2}, "squeeze()");
    test::require(Tensor::ones({1, 1}).squeeze().dim() == 0, "all-ones shape squeezes to 0-d");
    test::require(x.squeeze().shares_storage(x), "squeeze is a view");
    test::require(x.squeeze().to_vector<float>() == iota(6), "squeeze keeps values");
    test::require_throws<std::out_of_range>([&] { (void)x.squeeze(4); }, "squeeze bad dim");

    const Tensor input = leaf(iota(6), {1, 3, 1, 2});
    const Floats w = test::random_values(6, 3);
    test::weighted_loss(input.squeeze(), w).backward();
    test::require(input.grad().shape() == input.shape() &&
                      test::matches_f32(input.grad().to_vector<float>(), w),
                  "squeeze gradient");
}

void test_select() {
    const Dims shape{3, 4, 5};
    const Floats values = iota(60);
    const Tensor x = Tensor::from_vector(values, {3, 4, 5});
    for (int d = 0; d < 3; ++d) {
        for (std::int64_t i = -shape[static_cast<std::size_t>(d)];
             i < shape[static_cast<std::size_t>(d)]; ++i) {
            const Tensor s = x.select(d, i);
            const std::int64_t index = i < 0 ? i + shape[static_cast<std::size_t>(d)] : i;
            Dims out_shape = shape;
            out_shape.erase(out_shape.begin() + d);
            Floats want;
            for (std::int64_t flat = 0; flat < reference::count(out_shape); ++flat) {
                Dims full = reference::unravel(flat, out_shape);
                full.insert(full.begin() + d, index);
                want.push_back(values[reference::at(full, shape)]);
            }
            test::require(s.shape() == Shape(out_shape.begin(), out_shape.end()) &&
                              s.to_vector<float>() == want,
                          "select(" + std::to_string(d) + ", " + std::to_string(i) + ")");
        }
    }
    test::require(x.select(1, 2).shares_storage(x), "select is a view");
    test::require_throws<std::invalid_argument>([&] { (void)x.select(1, 4); }, "index too large");
    test::require_throws<std::invalid_argument>([&] { (void)x.select(1, -5); }, "index too small");

    // Gradient: the selected slice gets w, the rest zero; also through a transposed parent.
    const Tensor input = leaf(values, shape);
    const Floats w = test::random_values(15, 4);
    test::weighted_loss(input.transpose(0, 1).select(0, 2), w).backward();
    Floats want(60, 0.0f);
    for (std::int64_t a = 0; a < 3; ++a) {
        for (std::int64_t c = 0; c < 5; ++c) {
            want[static_cast<std::size_t>(a * 20 + 2 * 5 + c)] =
                w[static_cast<std::size_t>(a * 5 + c)];
        }
    }
    test::require(test::matches_f32(input.grad().to_vector<float>(), want),
                  "select gradient through a transpose");
}

void test_diagonal() {
    const Floats values = iota(12);
    const Tensor m = Tensor::from_vector(values, {3, 4});
    test::require(m.diagonal().to_vector<float>() == Floats{1, 6, 11}, "main diagonal");
    test::require(m.diagonal(1).to_vector<float>() == Floats{2, 7, 12}, "diagonal +1");
    test::require(m.diagonal(3).to_vector<float>() == Floats{4}, "diagonal +3");
    test::require(m.diagonal(4).numel() == 0, "diagonal past the corner is empty");
    test::require(m.diagonal(-1).to_vector<float>() == Floats{5, 10}, "diagonal -1");
    test::require(m.diagonal(-3).numel() == 0, "diagonal below the matrix is empty");
    test::require(m.diagonal(0, 1, 0).to_vector<float>() == Floats{1, 6, 11}, "swapped dims");
    test::require(m.diagonal().shares_storage(m), "diagonal is a view");

    // [2, 3, 4] diagonal of dims 0 and 2 with offset 1: shape [3, 1]: x[i][j][i + 1].
    const Floats v3 = iota(24);
    const Tensor t = Tensor::from_vector(v3, {2, 3, 4});
    const Tensor d = t.diagonal(1, 0, 2);
    test::require(d.shape() == Shape{3, 2}, "3-d diagonal shape");
    Floats want;
    for (std::int64_t j = 0; j < 3; ++j) {
        for (std::int64_t i = 0; i < 2; ++i) {
            want.push_back(v3[static_cast<std::size_t>(i * 12 + j * 4 + i + 1)]);
        }
    }
    test::require(d.to_vector<float>() == want, "3-d diagonal values");
    test::require_throws<std::invalid_argument>([&] { (void)m.diagonal(0, 1, 1); },
                                                "diagonal of one dimension");

    const Tensor input = leaf(values, {3, 4});
    test::weighted_loss(input.diagonal(-1), Floats{2.0f, 3.0f}).backward();
    Floats grad(12, 0.0f);
    grad[4] = 2.0f;
    grad[9] = 3.0f;
    test::require(input.grad().to_vector<float>() == grad, "diagonal gradient");
}

// ---- stack, unstack ------------------------------------------------------------------------------

void test_stack_unstack() {
    const Floats a = iota(6, 1.0f), b = iota(6, 100.0f), c = iota(6, 200.0f);
    const Tensor ta = Tensor::from_vector(a, {2, 3}), tb = Tensor::from_vector(b, {2, 3}),
                 tc = Tensor::from_vector(c, {2, 3});
    for (int axis : {0, 1, 2, -1, -3}) {
        const int dim = axis < 0 ? axis + 3 : axis;
        const Tensor s = stack({ta, tb, tc}, axis);
        Dims shape{2, 3};
        shape.insert(shape.begin() + dim, 3);
        test::require(s.shape() == Shape(shape.begin(), shape.end()), "stack shape");
        Floats want(18);
        for (std::int64_t flat = 0; flat < 18; ++flat) {
            Dims index = reference::unravel(flat, shape);
            const std::int64_t which = index[static_cast<std::size_t>(dim)];
            index.erase(index.begin() + dim);
            const Floats& from = which == 0 ? a : (which == 1 ? b : c);
            want[static_cast<std::size_t>(flat)] = from[reference::at(index, {2, 3})];
        }
        test::require(s.to_vector<float>() == want, "stack axis " + std::to_string(axis));
        const auto pieces = unstack(s, axis);
        test::require(pieces.size() == 3 && pieces[1].to_vector<float>() == b &&
                          pieces[2].shares_storage(s),
                      "unstack axis " + std::to_string(axis));
    }
    // Views as inputs.
    const Tensor transposed = Tensor::from_vector(iota(6), {3, 2}).transpose(0, 1);
    test::require(stack({transposed, ta}, 0).select(0, 0).to_vector<float>() ==
                      transposed.contiguous().to_vector<float>(),
                  "stack packs views");
    test::require_throws<std::invalid_argument>([] { (void)stack({}); }, "stack of nothing");
    test::require_throws<std::invalid_argument>([&] { (void)stack({ta, Tensor::zeros({3, 2})}); },
                                                "stack of different shapes");
    test::require_throws<std::invalid_argument>([&] { (void)stack({ta, tb}, 3); },
                                                "stack axis out of range");
    test::require_throws<std::invalid_argument>([&] { (void)unstack(ta, 2); },
                                                "unstack axis out of range");

    const Tensor la = leaf(a, {2, 3}), lb = leaf(b, {2, 3});
    const Floats w = test::random_values(12, 5);
    test::weighted_loss(stack({la, Tensor::from_vector(c, {2, 3}), lb}, 1).slice(1, 0, 3, 2), w)
        .backward();
    // stacked [2, 3, 3] at axis 1, then items 0 and 2 of that axis: la gets w[:, 0], lb w[:, 1].
    Floats grad_a, grad_b;
    for (std::int64_t i = 0; i < 2; ++i) {
        for (std::int64_t k = 0; k < 3; ++k) {
            grad_a.push_back(w[static_cast<std::size_t>(i * 6 + k)]);
            grad_b.push_back(w[static_cast<std::size_t>(i * 6 + 3 + k)]);
        }
    }
    test::require(la.grad().to_vector<float>() == grad_a && lb.grad().to_vector<float>() == grad_b,
                  "stack gradient");
}

// ---- arange ------------------------------------------------------------------------------------

void test_arange() {
    test::require(arange(5).to_vector<float>() == Floats{0, 1, 2, 3, 4}, "arange(5)");
    const Tensor f = arange(-1.0, 1.0, 0.3);
    Floats want;
    for (int i = 0; i < 7; ++i) {
        want.push_back(static_cast<float>(-1.0 + i * 0.3));
    }
    test::require(f.shape() == Shape{7} && test::matches_f32(f.to_vector<float>(), want),
                  "arange(-1, 1, 0.3)");
    test::require(arange(5.0, 0.0, -2.0).to_vector<float>() == Floats{5, 3, 1}, "negative step");
    test::require(arange(3.0, 3.0).numel() == 0, "empty arange");
    const Tensor i = arange(2.0, 11.0, 3.0, DType::I64);
    test::require(i.dtype() == DType::I64 &&
                      i.to_vector<std::int64_t>() == std::vector<std::int64_t>{2, 5, 8},
                  "i64 arange");
    // Large, so the parallel kernel splits it.
    const std::int64_t n = 300001;
    for (int threads : thread_counts()) {
        cpu::set_max_threads(threads);
        const auto big =
            arange(0.0, static_cast<double>(n), 1.0, DType::I64).to_vector<std::int64_t>();
        bool ok = static_cast<std::int64_t>(big.size()) == n;
        for (std::int64_t k = 0; ok && k < n; ++k) {
            ok = big[static_cast<std::size_t>(k)] == k;
        }
        test::require(ok, "large i64 arange threads=" + std::to_string(threads));
        Floats seq(static_cast<std::size_t>(n)), par(seq.size());
        cpu::arange_f32_sequential(seq.data(), n, 0.5, 0.25);
        cpu::arange_f32_parallel(par.data(), n, 0.5, 0.25);
        test::require(test::matches_f32(seq, par) && seq[1000] == 250.5f,
                      "arange kernels threads=" + std::to_string(threads));
    }
    cpu::set_max_threads(all_threads);
    test::require_throws<std::invalid_argument>([] { (void)arange(0.0, 1.0, 0.0); }, "step 0");
    test::require_throws<std::invalid_argument>([] { (void)arange(0.0, 1.0, -1.0); },
                                                "step away from end");
    test::require_throws<std::invalid_argument>([] { (void)arange(0.0, 1.5, 1.0, DType::I64); },
                                                "non-integral i64 bound");
    test::require_throws<std::invalid_argument>([] { (void)arange(0.0, 3.0, 1.0, DType::I32); },
                                                "unsupported dtype");
}

// ---- remapping copies ------------------------------------------------------------------------

void test_repeat() {
    const std::vector<std::pair<Dims, Dims>> cases = {
        {{3}, {2}},           {{2, 3}, {2, 1}},       {{2, 3}, {1, 3}},
        {{2, 3}, {2, 2, 2}},  {{2, 1, 3}, {1, 4, 1}}, {{4}, {0}},
        {{3, 2}, {1, 1}},     {{}, {3, 2}},           {{7, 9}, {3, 5}},
        {{1, 70000}, {2, 1}}, {{300, 257}, {1, 2}},   {{2, 50000}, {2, 1, 1}},
    };
    for (const auto& [shape, repeats] : cases) {
        check_copy_op(
            "repeat " + text(repeats), shape,
            [repeats = repeats](const Tensor& t) { return repeat(t, repeats); },
            [shape = shape, repeats = repeats](const Floats& x) {
                return reference::repeat(x, shape, repeats);
            });
    }
    test::require_throws<std::invalid_argument>([] { (void)repeat(Tensor::zeros({2, 3}), {2}); },
                                                "fewer repeats than dimensions");
    test::require_throws<std::invalid_argument>([] { (void)repeat(Tensor::zeros({2}), {-1}); },
                                                "negative repeat");
}

void test_flip_roll() {
    const std::vector<std::pair<Dims, std::vector<int>>> flips = {
        {{5}, {0}},           {{2, 3}, {1}},           {{2, 3}, {0}}, {{2, 3}, {0, 1}},
        {{2, 3, 4}, {-1, 0}}, {{3, 1, 4}, {1}},        {{4, 5}, {}},  {{300, 257}, {0}},
        {{3, 70001}, {1}},    {{2, 40000, 3}, {1, 2}},
    };
    for (const auto& [shape, dims] : flips) {
        std::vector<int> normalized;
        for (int d : dims) {
            normalized.push_back(d < 0 ? d + static_cast<int>(shape.size()) : d);
        }
        check_copy_op(
            "flip", shape, [dims = dims](const Tensor& t) { return flip(t, dims); },
            [shape = shape, normalized](const Floats& x) {
                return reference::flip(x, shape, normalized);
            });
    }
    test::require_throws<std::invalid_argument>([] { (void)flip(Tensor::zeros({2, 3}), {1, -1}); },
                                                "flip a dimension twice");

    struct RollCase {
        Dims shape, shifts;
        std::vector<int> dims;
    };

    const std::vector<RollCase> rolls = {
        {{5}, {2}, {0}},          {{5}, {-7}, {0}},         {{2, 3}, {1}, {1}},
        {{2, 3}, {1, 2}, {0, 1}}, {{3, 4}, {1, 2}, {1, 1}}, {{2, 3, 4}, {5}, {-1}},
        {{4, 6}, {0}, {1}},       {{300, 257}, {-30}, {1}}, {{3, 70001}, {12345, 1}, {1, 0}},
    };
    for (const RollCase& c : rolls) {
        std::vector<int> normalized;
        for (int d : c.dims) {
            normalized.push_back(d < 0 ? d + static_cast<int>(c.shape.size()) : d);
        }
        check_copy_op(
            "roll " + text(c.shifts), c.shape,
            [c](const Tensor& t) { return roll(t, c.shifts, c.dims); },
            [c, normalized](const Floats& x) {
                return reference::roll(x, c.shape, c.shifts, normalized);
            });
    }
    // Without dims: rolled as if flattened.
    check_copy_op(
        "roll flat", {3, 4}, [](const Tensor& t) { return roll(t, {5}); },
        [](const Floats& x) { return reference::roll(x, {12}, {5}, {0}); });
    test::require_throws<std::invalid_argument>([] { (void)roll(Tensor::zeros({2, 3}), {1, 2}); },
                                                "two shifts without dims");
    test::require_throws<std::invalid_argument>(
        [] { (void)roll(Tensor::zeros({2, 3}), {1}, {0, 1}); }, "shifts and dims differ");
}

void test_triangles() {
    const std::vector<Dims> shapes = {{4, 4}, {3, 5}, {5, 3},     {2, 3, 4},
                                      {1, 1}, {0, 3}, {600, 700}, {7, 256, 257}};
    for (const Dims& shape : shapes) {
        for (std::int64_t diagonal : {-2, -1, 0, 1, 3, 10}) {
            for (bool upper : {false, true}) {
                check_copy_op(
                    std::string(upper ? "triu " : "tril ") + std::to_string(diagonal), shape,
                    [diagonal, upper](const Tensor& t) {
                        return upper ? triu(t, diagonal) : tril(t, diagonal);
                    },
                    [shape, diagonal, upper](const Floats& x) {
                        return reference::triangle(x, shape, diagonal, upper);
                    });
            }
        }
    }
    // The kernels directly, sequential against parallel.
    const Floats x = test::random_values(600 * 700, 2);
    Floats seq(x.size()), par(x.size());
    cpu::triangle_f32_sequential(x.data(), seq.data(), 1, 600, 700, 5, false);
    for (int threads : thread_counts()) {
        cpu::set_max_threads(threads);
        cpu::triangle_f32_parallel(x.data(), par.data(), 1, 600, 700, 5, false);
        test::require(test::matches_f32(seq, par),
                      "tril kernels threads=" + std::to_string(threads));
    }
    cpu::set_max_threads(all_threads);
    test::require_throws<std::invalid_argument>([] { (void)tril(Tensor::zeros({3})); },
                                                "tril of a vector");
}

void test_pad_modes() {
    struct PadCase {
        Dims shape;
        std::vector<std::int64_t> padding; // from the last dimension, as the public op
    };

    const std::vector<PadCase> cases = {
        {{5}, {2, 3}},
        {{5}, {4, 4}},
        {{3, 4}, {1, 2, 2, 0}},
        {{3, 4}, {0, 0, 1, 1}},
        {{2, 3, 4}, {3, 1}},
        {{1, 4}, {2, 2}},
        {{2, 3, 4}, {1, 1, 2, 2, 1, 0}},
        {{300, 257}, {5, 7}},
        {{3, 70001}, {2, 2, 1, 1}},
        {{40000, 3}, {0, 0, 3, 2}},
    };
    for (const PadCase& c : cases) {
        Dims before(c.shape.size(), 0), after(c.shape.size(), 0);
        for (std::size_t pair = 0; pair < c.padding.size() / 2; ++pair) {
            before[c.shape.size() - 1 - pair] = c.padding[2 * pair];
            after[c.shape.size() - 1 - pair] = c.padding[2 * pair + 1];
        }
        for (const PadMode mode : {PadMode::Reflect, PadMode::Replicate}) {
            const bool reflect = mode == PadMode::Reflect;
            bool valid = true;
            for (std::size_t d = 0; d < c.shape.size(); ++d) {
                valid = valid && (!reflect || (before[d] < c.shape[d] && after[d] < c.shape[d]));
            }
            if (!valid) {
                continue;
            }
            check_copy_op(
                std::string(reflect ? "reflect pad " : "replicate pad ") + text(c.padding), c.shape,
                [c, mode](const Tensor& t) { return pad(t, c.padding, mode); },
                [c, before, after, reflect](const Floats& x) {
                    return reference::pad_mode(x, c.shape, before, after, reflect);
                });
        }
    }
    // The examples of the header.
    const Tensor x = Tensor::from_vector(Floats{1, 2, 3}, {3});
    test::require(pad(x, {2, 2}, PadMode::Reflect).to_vector<float>() ==
                      Floats{3, 2, 1, 2, 3, 2, 1},
                  "reflect example");
    test::require(pad(x, {2, 2}, PadMode::Replicate).to_vector<float>() ==
                      Floats{1, 1, 1, 2, 3, 3, 3},
                  "replicate example");
    test::require_throws<std::invalid_argument>([&] { (void)pad(x, {3, 0}, PadMode::Reflect); },
                                                "reflect as wide as the dimension");
    test::require_throws<std::invalid_argument>(
        [] { (void)pad(Tensor::zeros({2, 0}), {1, 0}, PadMode::Replicate); },
        "replicate an empty dimension");

    // Constant padding now records autograd too: the gradient is the inner part.
    const Tensor input = leaf(iota(6), {2, 3});
    const Floats w = test::random_values(5 * 4, 6);
    test::weighted_loss(pad(input, {1, 0, 2, 1}, 9.0f), w).backward();
    Floats want;
    for (std::int64_t i = 0; i < 2; ++i) {
        for (std::int64_t j = 0; j < 3; ++j) {
            want.push_back(w[static_cast<std::size_t>((i + 2) * 4 + j + 1)]);
        }
    }
    test::require(input.grad().to_vector<float>() == want, "constant pad gradient");
}

// The remap kernels directly: the same maps through the sequential and parallel versions.
void test_remap_kernels() {
    const std::int64_t rows = 513, cols = 300;
    const Floats x = test::random_values(rows * cols, 3);
    std::vector<std::int64_t> row_map, col_map;
    for (std::int64_t r = 0; r < rows + 4; ++r) {
        row_map.push_back(std::min<std::int64_t>(std::max<std::int64_t>(r - 2, 0), rows - 1));
    }
    for (std::int64_t c = 0; c < cols; ++c) {
        col_map.push_back(c % 7 == 0 ? cols - 1 - c : (c * 13) % cols); // runs of every kind
    }
    const std::int64_t in_shape[] = {rows, cols, 1};
    const std::int64_t out_shape[] = {rows + 4, cols, 1};
    const std::int64_t* maps[] = {row_map.data(), col_map.data()};
    cpu::Remap remap;
    remap.ndim = 2;
    remap.in_shape = in_shape;
    remap.out_shape = out_shape;
    remap.maps = maps;
    Floats want(static_cast<std::size_t>((rows + 4) * cols));
    for (std::int64_t r = 0; r < rows + 4; ++r) {
        for (std::int64_t c = 0; c < cols; ++c) {
            want[static_cast<std::size_t>(r * cols + c)] =
                x[static_cast<std::size_t>(row_map[static_cast<std::size_t>(r)] * cols +
                                           col_map[static_cast<std::size_t>(c)])];
        }
    }
    Floats seq(want.size()), par(want.size());
    cpu::remap_f32_sequential(x.data(), seq.data(), remap);
    test::require(test::matches_f32(seq, want), "remap sequential");
    for (int threads : thread_counts()) {
        cpu::set_max_threads(threads);
        cpu::remap_f32_parallel(x.data(), par.data(), remap);
        test::require(test::matches_f32(par, want),
                      "remap parallel threads=" + std::to_string(threads));
    }
    cpu::set_max_threads(all_threads);
}

// ---- sum_to_shape ------------------------------------------------------------------------------

void test_sum_to_shape() {
    struct Case {
        Dims shape, target;
    };

    const std::vector<Case> cases = {
        {{4, 3}, {3}},
        {{4, 3}, {1, 3}},
        {{4, 3}, {4, 1}},
        {{4, 3}, {1}},
        {{4, 3}, {}},
        {{2, 3, 4}, {3, 1}},
        {{2, 3, 4}, {2, 1, 4}},
        {{2, 1, 4}, {1, 1, 4}},
        {{5, 0}, {1, 0}},
        {{0, 3}, {3}},
        {{8192, 768}, {768}},
        {{768, 8192}, {768, 1}},
        {{3, 1000000}, {3, 1}},
        {{1000003}, {1}},
        {{64, 70, 300}, {70, 1}},
        {{40000, 3}, {1, 3}},
        {{2, 3, 2, 3, 2, 3}, {3, 1, 3, 1, 3}},
    };
    for (const Case& c : cases) {
        const std::int64_t n = reference::count(c.shape);
        const Floats x = test::random_values(n, 21);
        Dims padded(c.shape.size() - c.target.size(), 1);
        padded.insert(padded.end(), c.target.begin(), c.target.end());
        const auto want = reference::sum_to_shape(x, c.shape, padded);
        Floats first;
        for (int threads : thread_counts()) {
            cpu::set_max_threads(threads);
            const Tensor out =
                sum_to_shape(Tensor::from_vector(x, Shape(c.shape.begin(), c.shape.end())),
                             Shape(c.target.begin(), c.target.end()));
            test::require(out.shape() == Shape(c.target.begin(), c.target.end()),
                          "sum_to_shape shape " + text(c.target));
            const Floats got = out.to_vector<float>();
            test::require_close(got, want, 1e-5, 1e-6,
                                "sum_to_shape " + text(c.shape) + " -> " + text(c.target));
            if (first.empty()) {
                first = got;
            }
            test::require(test::matches_f32(got, first),
                          "sum_to_shape same bits threads=" + std::to_string(threads));
        }
        // The sequential kernel gives the same bits as the parallel one.
        if (n > 0 && reference::count(padded) > 0) {
            Floats seq(static_cast<std::size_t>(reference::count(padded)));
            cpu::sum_to_shape_f32_sequential(x.data(), seq.data(), c.shape.data(), padded.data(),
                                             static_cast<int>(c.shape.size()));
            test::require(test::matches_f32(seq, first),
                          "sum_to_shape sequential kernel " + text(c.shape));
        }
    }
    cpu::set_max_threads(all_threads);
    // Equal shapes give a copy; the gradient is the expanded upstream gradient.
    const Tensor input = leaf(iota(6), {2, 3});
    const Tensor same = sum_to_shape(input, {2, 3});
    test::require(!same.shares_storage(input) && same.to_vector<float>() == iota(6), "copy");
    test::weighted_loss(sum_to_shape(input, {3}), Floats{1, 2, 3}).backward();
    test::require(input.grad().to_vector<float>() == Floats{1, 2, 3, 1, 2, 3},
                  "sum_to_shape gradient");
    test::require_throws<std::invalid_argument>(
        [] { (void)sum_to_shape(Tensor::zeros({4, 3}), {2, 3}); }, "size that is neither");
    test::require_throws<std::invalid_argument>(
        [] { (void)sum_to_shape(Tensor::zeros({3}), {1, 3}); }, "higher rank target");
}

// ---- gather / index_select backward ---------------------------------------------------------

void test_index_backward() {
    // index_select backward: small cases, repeated indices, the column path (many output rows)
    // and the grouped path (one long axis with few columns).
    struct SelectCase {
        Dims input;
        int axis;
        std::int64_t count;
    };

    const std::vector<SelectCase> selects = {
        {{5}, 0, 8},           {{4, 3}, 0, 6},          {{4, 3}, 1, 5},
        {{2, 3, 4}, 1, 7},     {{1000, 16}, 0, 100000}, {{50, 400, 3}, 1, 700},
        {{3, 2000}, 1, 50000}, {{6, 4}, 0, 0},
    };
    for (const SelectCase& c : selects) {
        const std::int64_t axis_size = c.input[static_cast<std::size_t>(c.axis)];
        std::vector<std::int64_t> index(static_cast<std::size_t>(c.count));
        for (std::size_t j = 0; j < index.size(); ++j) {
            index[j] =
                static_cast<std::int64_t>((j * 7919 + j / 3) % static_cast<std::size_t>(axis_size));
        }
        Dims gshape = c.input;
        gshape[static_cast<std::size_t>(c.axis)] = c.count;
        const Floats g = test::random_values(reference::count(gshape), 31);
        const Floats want = reference::index_select_backward(g, index, c.input, c.axis);
        const Tensor gt = Tensor::from_vector(g, Shape(gshape.begin(), gshape.end()));
        const Tensor it = Tensor::from_vector(index, {c.count});
        for (int threads : thread_counts()) {
            cpu::set_max_threads(threads);
            const Tensor out =
                index_select_backward(gt, it, Shape(c.input.begin(), c.input.end()), c.axis);
            test::require(test::matches_f32(out.to_vector<float>(), want),
                          "index_select_backward " + text(c.input) + " axis " +
                              std::to_string(c.axis) + " threads=" + std::to_string(threads));
        }
    }
    cpu::set_max_threads(all_threads);

    // gather backward, including an index smaller than the input in the other dimensions.
    struct GatherCase {
        Dims input, index;
        int axis;
    };

    const std::vector<GatherCase> gathers = {
        {{5}, {9}, 0},
        {{3, 4}, {3, 6}, 1},
        {{3, 4}, {5, 4}, 0},
        {{4, 5, 6}, {2, 3, 4}, 1},
        {{4, 5, 6}, {4, 5, 9}, 2},
        {{300, 400}, {300, 500}, 1},
        {{70000, 2}, {90000, 2}, 0},
        {{2, 3}, {2, 0}, 1},
    };
    for (const GatherCase& c : gathers) {
        const std::int64_t axis_size = c.input[static_cast<std::size_t>(c.axis)];
        const std::int64_t n = reference::count(c.index);
        std::vector<std::int64_t> index(static_cast<std::size_t>(n));
        for (std::size_t j = 0; j < index.size(); ++j) {
            index[j] =
                static_cast<std::int64_t>((j * 104729 + 3) % static_cast<std::size_t>(axis_size));
        }
        const Floats g = test::random_values(n, 32);
        const Floats want = reference::gather_backward(g, index, c.index, c.input, c.axis);
        const Tensor gt = Tensor::from_vector(g, Shape(c.index.begin(), c.index.end()));
        const Tensor it = Tensor::from_vector(index, Shape(c.index.begin(), c.index.end()));
        for (int threads : thread_counts()) {
            cpu::set_max_threads(threads);
            const Tensor out =
                gather_backward(gt, it, Shape(c.input.begin(), c.input.end()), c.axis);
            test::require(test::matches_f32(out.to_vector<float>(), want),
                          "gather_backward " + text(c.input) +
                              " threads=" + std::to_string(threads));
        }
    }
    cpu::set_max_threads(all_threads);

    // Autograd through gather and index_select; changing the indices afterwards changes nothing.
    const Tensor x = leaf(iota(12), {3, 4});
    Tensor idx = Tensor::from_vector(std::vector<std::int64_t>{2, 0, 2, 2}, {4});
    const Tensor picked = index_select(x, idx, 1);
    idx = Tensor::from_vector(std::vector<std::int64_t>{1, 1, 1, 1}, {4});
    const Floats w = test::random_values(12, 33);
    test::weighted_loss(picked, w).backward();
    test::require(test::matches_f32(x.grad().to_vector<float>(),
                                    reference::index_select_backward(w, {2, 0, 2, 2}, {3, 4}, 1)),
                  "index_select autograd");
    const Tensor y = leaf(iota(12), {3, 4});
    const std::vector<std::int64_t> gidx{3, 3, 0, 1, 2, 2};
    test::weighted_loss(gather(y, Tensor::from_vector(gidx, {3, 2}), 1), Floats{1, 2, 3, 4, 5, 6})
        .backward();
    test::require(y.grad().to_vector<float>() ==
                      reference::gather_backward({1, 2, 3, 4, 5, 6}, gidx, {3, 2}, {3, 4}, 1),
                  "gather autograd");

    const Tensor g2 = Tensor::zeros({2, 3});
    test::require_throws<std::invalid_argument>(
        [&] {
            (void)index_select_backward(
                g2, Tensor::from_vector(std::vector<std::int64_t>{0, 5, 1}, {3}), {2, 4}, 1);
        },
        "index out of range");
    test::require_throws<std::invalid_argument>(
        [&] {
            (void)index_select_backward(
                g2, Tensor::from_vector(std::vector<std::int64_t>{0, 1}, {2}), {2, 4}, 1);
        },
        "gradient shape mismatch");
    test::require_throws<std::invalid_argument>(
        [&] { (void)gather_backward(g2, Tensor::zeros({2, 3}, DType::I64), {2, 4}, 2); },
        "gather_backward axis");
}

} // namespace

int main() {
    int failed = 0;
    failed += test::run("squeeze", test_squeeze);
    failed += test::run("select", test_select);
    failed += test::run("diagonal", test_diagonal);
    failed += test::run("stack and unstack", test_stack_unstack);
    failed += test::run("arange", test_arange);
    failed += test::run("repeat", test_repeat);
    failed += test::run("flip and roll", test_flip_roll);
    failed += test::run("tril and triu", test_triangles);
    failed += test::run("reflect and replicate pad", test_pad_modes);
    failed += test::run("remap kernels", test_remap_kernels);
    failed += test::run("sum_to_shape", test_sum_to_shape);
    failed += test::run("gather and index_select backward", test_index_backward);
    return failed == 0 ? 0 : 1;
}
