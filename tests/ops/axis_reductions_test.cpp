// sum_of_squares, any, all, logsumexp, cumsum, norm and normalize: against the double references in
// tests/reference/axis_reductions.hpp on every axis and keepdim, gradients (reference and finite
// differences) and autograd, the sequential versus parallel kernels at several thread counts
// (including long axes split into blocks), special values, views, empty shapes and errors.
#include "backends/cpu/ops/reduction/axis_reductions.hpp"
#include "backends/cpu/ops/simd_exp.hpp"
#include "backends/cpu/threads.hpp"
#include "gradient_check.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/axis_reductions.hpp"
#include "test_util.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mensurflow;

namespace {

#ifdef MENSURFLOW_EXP_AVX2
MENSURFLOW_EXP_TARGET void vector_exp8(const float* in, float* out) {
    _mm256_storeu_ps(out, cpu::simd::exp_avx2(_mm256_loadu_ps(in)));
}
#endif

const float nan = std::numeric_limits<float>::quiet_NaN();
const float inf = std::numeric_limits<float>::infinity();
const double dinf = std::numeric_limits<double>::infinity();

Shape reduced(const Shape& shape, int axis, bool keepdim) {
    Shape out = shape;
    if (keepdim) {
        out[static_cast<std::size_t>(axis)] = 1;
    } else {
        out.erase(out.begin() + axis);
    }
    return out;
}

std::string describe(const Shape& shape, int axis, bool keepdim) {
    return to_string(shape) + " axis " + std::to_string(axis) + (keepdim ? " keepdim" : "");
}

const std::vector<Shape> shapes = {{7}, {5, 3}, {3, 5}, {1, 9}, {4, 1}, {17, 31}, {2, 3, 4},
                                   {2, 3, 4, 5}, {3, 300, 2}};

std::vector<float> bytes_as_floats(const Tensor& t) {
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(t.numel()));
    t.copy_to_host(bytes.data());
    return std::vector<float>(bytes.begin(), bytes.end());
}

// Autograd of a reduction against a reference gradient.
void check_autograd(const std::function<Tensor(const Tensor&)>& f, const std::vector<float>& x,
                    const Shape& shape, const std::vector<double>& want_for_weights,
                    const std::vector<float>& weights, double tol, const std::string& label) {
    Tensor leaf = Tensor::from_vector(x, shape);
    leaf.set_requires_grad();
    test::weighted_loss(f(leaf), weights).backward();
    test::require_close(leaf.grad().to_vector<float>(), want_for_weights, tol, tol,
                        label + ": autograd");
}

void test_against_reference() {
    std::uint32_t seed = 1;
    for (const Shape& shape : shapes) {
        const auto x = test::random_values(numel(shape), seed++, -2.0f, 3.0f);
        const Tensor tx = Tensor::from_vector(x, shape);
        for (int axis = 0; axis < static_cast<int>(shape.size()); ++axis) {
            const auto d = reference::dims(shape, axis);
            for (bool keepdim : {false, true}) {
                const std::string label = describe(shape, axis, keepdim);
                const Shape out_shape = reduced(shape, axis, keepdim);
                const auto g = test::random_values(numel(out_shape), seed++);

                // sum_of_squares
                const Tensor ss = sum_of_squares(tx, axis, keepdim, Execution::CPU);
                test::require(ss.shape() == out_shape, label + ": sum_of_squares shape");
                test::require_close(ss.to_vector<float>(), reference::sum_of_squares(x, d), 1e-6,
                                    1e-6, label + ": sum_of_squares");
                std::vector<double> want_ss(x.size());
                for (std::int64_t o = 0; o < d.outer; ++o) {
                    for (std::int64_t i = 0; i < d.inner; ++i) {
                        for (std::int64_t r = 0; r < d.width; ++r) {
                            const auto k = reference::at(d, o, r, i);
                            want_ss[k] = 2.0 * x[k] * g[static_cast<std::size_t>(o * d.inner + i)];
                        }
                    }
                }
                check_autograd([&](const Tensor& t) { return sum_of_squares(t, axis, keepdim); },
                               x, shape, want_ss, g, 1e-5, label + " sum_of_squares");

                // any / all on values with zeros mixed in
                std::vector<float> mixed = x;
                for (std::size_t k = 0; k < mixed.size(); k += 3) {
                    mixed[k] = 0.0f;
                }
                const Tensor tm = Tensor::from_vector(mixed, shape);
                const Tensor an = any(tm, axis, keepdim);
                test::require(an.dtype() == DType::Bool && an.shape() == out_shape,
                              label + ": any dtype and shape");
                test::require_close(bytes_as_floats(an), reference::any(mixed, d), 0, 0,
                                    label + ": any");
                test::require_close(bytes_as_floats(all(tm, axis, keepdim)),
                                    reference::all(mixed, d), 0, 0, label + ": all");

                // logsumexp
                test::require_close(logsumexp(tx, axis, keepdim).to_vector<float>(),
                                    reference::logsumexp(x, d), 1e-6, 1e-6,
                                    label + ": logsumexp");
                const auto want_lse = reference::logsumexp_backward(x, d, g);
                test::require_close(logsumexp_backward(Tensor::from_vector(g, out_shape), tx, axis,
                                                       keepdim)
                                        .to_vector<float>(),
                                    want_lse, 1e-6, 1e-5, label + ": logsumexp backward");
                check_autograd([&](const Tensor& t) { return logsumexp(t, axis, keepdim); }, x,
                               shape, want_lse, g, 1e-5, label + " logsumexp");

                // norm, p = 1, 2, 3, 0.5, inf
                for (double p : {1.0, 2.0, 3.0, 0.5, dinf}) {
                    const std::string pl = label + " p " + std::to_string(p);
                    test::require_close(norm(tx, p, axis, keepdim).to_vector<float>(),
                                        reference::norm(x, d, p), 1e-6, 2e-6, pl + ": norm");
                    const auto want_n = reference::norm_backward(x, d, p, g);
                    test::require_close(norm_backward(Tensor::from_vector(g, out_shape), tx, p,
                                                      axis, keepdim)
                                            .to_vector<float>(),
                                        want_n, 1e-6, 1e-5, pl + ": norm backward");
                    check_autograd([&](const Tensor& t) { return norm(t, p, axis, keepdim); }, x,
                                   shape, want_n, g, 1e-5, pl + " norm");
                }
            }

            // cumsum and normalize keep x's shape.
            const auto gx = test::random_values(static_cast<std::int64_t>(x.size()), seed++);
            for (bool reverse : {false, true}) {
                const std::string label = describe(shape, axis, false) + (reverse ? " reverse" : "");
                test::require_close(cumsum(tx, axis, reverse).to_vector<float>(),
                                    reference::cumsum(x, d, reverse), 1e-5, 1e-6,
                                    label + ": cumsum");
                check_autograd([&](const Tensor& t) { return cumsum(t, axis, reverse); }, x, shape,
                               reference::cumsum(gx, d, !reverse), gx, 1e-5, label + " cumsum");
            }
            for (double p : {1.0, 2.0, 3.0, dinf}) {
                const std::string label = describe(shape, axis, false) + " p " + std::to_string(p);
                test::require_close(normalize(tx, p, axis).to_vector<float>(),
                                    reference::normalize(x, d, p, 1e-12), 1e-6, 1e-5,
                                    label + ": normalize");
                const auto want = reference::normalize_backward(x, d, p, 1e-12, gx);
                test::require_close(
                    normalize_backward(Tensor::from_vector(gx, shape), tx, p, axis).to_vector<float>(),
                    want, 1e-5, 1e-4, label + ": normalize backward");
                check_autograd([&](const Tensor& t) { return normalize(t, p, axis); }, x, shape,
                               want, gx, 1e-4, label + " normalize");
            }
        }
    }
}

// The normalize gradient against central differences (independent of the reference formula).
void test_normalize_finite_differences() {
    const Shape shape{3, 4};
    const auto x = test::random_values(12, 77, -1.0f, 1.0f);
    const auto w = test::random_values(12, 78);
    for (double p : {1.5, 2.0, 3.0}) {
        const auto numeric = test::numeric_gradient(
            [&](const std::vector<float>& v) {
                return normalize(Tensor::from_vector(v, shape), p, 1).to_vector<float>();
            },
            x, w, 1e-3f);
        test::require_close(normalize_backward(Tensor::from_vector(w, shape),
                                               Tensor::from_vector(x, shape), p, 1)
                                .to_vector<float>(),
                            numeric, 2e-3, 2e-2, "normalize finite differences p " +
                                                     std::to_string(p));
    }
}

void test_whole_tensor() {
    const auto x = test::random_values(60, 5, -2.0f, 2.0f);
    const Shape shape{3, 4, 5};
    const Tensor tx = Tensor::from_vector(x, shape);
    const reference::Dims d{1, 60, 1};
    test::require(sum_of_squares(tx).shape() == Shape{}, "whole sum_of_squares is a scalar");
    test::require_close(sum_of_squares(tx).to_vector<float>(), reference::sum_of_squares(x, d),
                        1e-6, 1e-6, "whole sum_of_squares");
    test::require_close(norm(tx).to_vector<float>(), reference::norm(x, d, 2.0), 1e-6, 1e-6,
                        "whole norm");
    test::require_close(norm(tx, 1.0).to_vector<float>(), reference::norm(x, d, 1.0), 1e-6, 1e-6,
                        "whole L1 norm");
    test::require(any(tx).shape() == Shape{} && bytes_as_floats(any(tx))[0] == 1.0f,
                  "whole any");
    test::require(bytes_as_floats(all(Tensor::zeros({2, 2})))[0] == 0.0f, "whole all of zeros");
    // Autograd through the whole-tensor norm of a transposed view.
    Tensor leaf = Tensor::from_vector(x, {6, 10});
    leaf.set_requires_grad();
    norm(leaf.transpose(0, 1)).backward();
    const double n = reference::norm(x, d, 2.0)[0];
    std::vector<double> want(x.size());
    for (std::size_t k = 0; k < x.size(); ++k) {
        want[k] = x[k] / n;
    }
    test::require_close(leaf.grad().to_vector<float>(), want, 1e-6, 1e-5, "whole norm autograd");
}

void test_special_values() {
    // logsumexp: -inf lines, +inf, NaN, empty.
    const Tensor x = Tensor::from_vector(
        std::vector<float>{-inf, -inf, -inf, 1, inf, 2, 1, nan, 2, 1000, 1000, -1000}, {4, 3});
    const auto lse = logsumexp(x, 1).to_vector<float>();
    test::require(lse[0] == -inf, "logsumexp of -inf is -inf");
    test::require(lse[1] == inf, "logsumexp with +inf is +inf");
    test::require(std::isnan(lse[2]), "logsumexp with NaN is NaN");
    test::require(std::abs(lse[3] - (1000.0f + std::log(2.0f))) < 1e-3f,
                  "logsumexp does not overflow");
    test::require(logsumexp(Tensor::empty({2, 0}), 1).to_vector<float>()[0] == -inf,
                  "logsumexp of an empty axis is -inf");
    const auto g = logsumexp_backward(Tensor::ones({4}), x, 1).to_vector<float>();
    test::require(g[0] == 0.0f && g[1] == 0.0f && g[2] == 0.0f, "-inf line has zero gradient");

    // any / all: NaN is true; empty axes; Bool input.
    test::require(bytes_as_floats(any(Tensor::from_vector(std::vector<float>{0, nan, 0}, {3})))[0] ==
                      1.0f,
                  "NaN counts as nonzero");
    test::require(bytes_as_floats(any(Tensor::empty({0})))[0] == 0.0f, "any of nothing is false");
    test::require(bytes_as_floats(all(Tensor::empty({0})))[0] == 1.0f, "all of nothing is true");
    const std::vector<std::uint8_t> mask{1, 0, 0, 0, 1, 1};
    const Tensor b = Tensor::from_host(mask.data(), {2, 3}, DType::Bool);
    test::require_close(bytes_as_floats(any(b, 1)), std::vector<float>{1, 1}, 0, 0, "Bool any");
    test::require_close(bytes_as_floats(all(b, 0)), std::vector<float>{0, 0, 0}, 0, 0, "Bool all");
    test::require_close(bytes_as_floats(all(b, 1)), std::vector<float>{0, 0}, 0, 0, "Bool all 1");

    // norm: NaN, inf, empty; inf-norm ties share the gradient.
    const auto n = norm(Tensor::from_vector(std::vector<float>{1, nan, inf, 2}, {2, 2}), 2.0, 1)
                       .to_vector<float>();
    test::require(std::isnan(n[0]) && n[1] == inf, "norm with NaN and inf");
    test::require(norm(Tensor::empty({0})).to_vector<float>()[0] == 0.0f, "norm of nothing is 0");
    const Tensor ties = Tensor::from_vector(std::vector<float>{3, -3, 1, 3}, {4});
    test::require_close(norm_backward(Tensor::ones({}), ties, dinf, 0).to_vector<float>(),
                        std::vector<float>{1.0f / 3, -1.0f / 3, 0, 1.0f / 3}, 1e-7, 0,
                        "inf-norm ties");
    // L2 gradient at zero is zero, not NaN.
    test::require_close(norm_backward(Tensor::ones({}), Tensor::zeros({3}), 2.0, 0)
                            .to_vector<float>(),
                        std::vector<float>{0, 0, 0}, 0, 0, "L2 gradient at 0");

    // normalize: a zero line stays zero; below eps the gradient is grad / eps.
    test::require_close(normalize(Tensor::zeros({2, 3})).to_vector<float>(),
                        std::vector<float>(6, 0.0f), 0, 0, "normalize of zeros");
    test::require_close(normalize_backward(Tensor::ones({1, 2}), Tensor::zeros({1, 2}), 2.0, 1, 0.5)
                            .to_vector<float>(),
                        std::vector<float>{2, 2}, 0, 0, "normalize gradient below eps");

    // cumsum of an empty axis and of a scalar-like axis.
    test::require(cumsum(Tensor::empty({3, 0}), 1).shape() == (Shape{3, 0}), "empty cumsum");
    test::require_close(cumsum(Tensor::from_vector(std::vector<float>{1, 2, 3}, {3}), 0)
                            .to_vector<float>(),
                        std::vector<float>{1, 3, 6}, 0, 0, "small cumsum");
}

// Sequential versus parallel kernels at several thread counts. Each case states whether the
// parallel kernel splits the axis (then only the same bits at every thread count are promised).
void test_parallel() {
    struct Case {
        Shape shape;
        int axis;
    };
    const std::vector<Case> cases = {
        {{1 << 17}, 0},      {{3, 70000}, 1},     {{70000, 3}, 0},   {{2, 40000, 5}, 1},
        {{513, 129}, 1},     {{64, 2048}, 0},     {{3, 1000, 300}, 1}, {{200, 7}, 1},
        {{20000, 64}, 0},    {{5000, 700}, 0},    {{40000}, 0},
    };
    const int original = cpu::max_threads();
    for (const Case& c : cases) {
        const auto n = numel(c.shape);
        const auto x = test::random_values(n, 11, -3.0f, 3.0f);
        const auto d_ref = reference::dims(c.shape, c.axis);
        const cpu::AxisDims d{d_ref.outer, d_ref.width, d_ref.inner};
        const auto outputs = static_cast<std::size_t>(d.outer * d.inner);
        const bool split = cpu::splits_axis(d);
        const auto g = test::random_values(static_cast<std::int64_t>(outputs), 12);
        const auto gx = test::random_values(n, 13);

        using Run = std::function<std::vector<float>(bool)>;
        auto out_buffer = [&](std::size_t size) { return std::vector<float>(size); };
        const std::vector<std::pair<std::string, Run>> runs = {
            {"sum_of_squares",
             [&](bool par) {
                 auto o = out_buffer(outputs);
                 (par ? cpu::sum_of_squares_f32_parallel : cpu::sum_of_squares_f32_sequential)(
                     x.data(), o.data(), d);
                 return o;
             }},
            {"logsumexp",
             [&](bool par) {
                 auto o = out_buffer(outputs);
                 (par ? cpu::logsumexp_f32_parallel : cpu::logsumexp_f32_sequential)(x.data(),
                                                                                     o.data(), d);
                 return o;
             }},
            {"cumsum",
             [&](bool par) {
                 auto o = out_buffer(x.size());
                 (par ? cpu::cumsum_f32_parallel : cpu::cumsum_f32_sequential)(x.data(), o.data(),
                                                                               d, false);
                 return o;
             }},
            {"cumsum reverse",
             [&](bool par) {
                 auto o = out_buffer(x.size());
                 (par ? cpu::cumsum_f32_parallel : cpu::cumsum_f32_sequential)(x.data(), o.data(),
                                                                               d, true);
                 return o;
             }},
            {"norm 2",
             [&](bool par) {
                 auto o = out_buffer(outputs);
                 (par ? cpu::norm_f32_parallel : cpu::norm_f32_sequential)(x.data(), o.data(), d,
                                                                           2.0);
                 return o;
             }},
            {"norm inf",
             [&](bool par) {
                 auto o = out_buffer(outputs);
                 (par ? cpu::norm_f32_parallel : cpu::norm_f32_sequential)(x.data(), o.data(), d,
                                                                           dinf);
                 return o;
             }},
            {"norm backward 3",
             [&](bool par) {
                 auto nv = out_buffer(outputs);
                 cpu::norm_f32_sequential(x.data(), nv.data(), d, 3.0);
                 auto o = out_buffer(x.size());
                 (par ? cpu::norm_backward_f32_parallel : cpu::norm_backward_f32_sequential)(
                     x.data(), nv.data(), g.data(), o.data(), d, 3.0);
                 return o;
             }},
            {"normalize",
             [&](bool par) {
                 auto o = out_buffer(x.size());
                 (par ? cpu::normalize_f32_parallel : cpu::normalize_f32_sequential)(
                     x.data(), o.data(), d, 2.0, 1e-12);
                 return o;
             }},
            {"normalize backward",
             [&](bool par) {
                 auto o = out_buffer(x.size());
                 (par ? cpu::normalize_backward_f32_parallel
                      : cpu::normalize_backward_f32_sequential)(x.data(), gx.data(), o.data(), d,
                                                                2.0, 1e-12);
                 return o;
             }},
            {"logsumexp backward",
             [&](bool par) {
                 auto lse = out_buffer(outputs);
                 cpu::logsumexp_f32_sequential(x.data(), lse.data(), d);
                 auto o = out_buffer(x.size());
                 (par ? cpu::logsumexp_backward_f32_parallel
                      : cpu::logsumexp_backward_f32_sequential)(x.data(), lse.data(), g.data(),
                                                                o.data(), d);
                 return o;
             }},
        };
        for (const auto& [name, run] : runs) {
            cpu::set_max_threads(1);
            const auto seq = run(false);
            std::vector<float> first;
            for (int threads : {1, 2, 3, 7, 12, 24}) {
                cpu::set_max_threads(threads);
                const auto par = run(true);
                const std::string label = name + " " + to_string(c.shape) + " axis " +
                                          std::to_string(c.axis) + " threads " +
                                          std::to_string(threads);
                if (first.empty()) {
                    first = par;
                }
                test::require_close(par, first, 0, 0, label + ": same bits at every thread count");
                // Without a split the parallel kernel must be exactly the sequential one. The max
                // norm and the backward passes that reduce nothing are exact either way.
                const bool exact = !split || name == "norm inf" || name == "norm backward 3" ||
                                   name == "logsumexp backward";
                test::require_close(par, seq, exact ? 0.0 : 1e-6, exact ? 0.0 : 1e-6,
                                    label + (exact ? ": exactly sequential" : ": vs sequential"));
            }
        }
        // any / all exact.
        std::vector<float> zeros_mixed = x;
        for (std::size_t k = 0; k < zeros_mixed.size(); k += 2) {
            zeros_mixed[k] = 0.0f;
        }
        std::vector<std::uint8_t> s_any(outputs), p_any(outputs), s_all(outputs), p_all(outputs);
        cpu::set_max_threads(1);
        cpu::any_f32_sequential(zeros_mixed.data(), s_any.data(), d);
        cpu::all_f32_sequential(x.data(), s_all.data(), d);
        cpu::set_max_threads(12);
        cpu::any_f32_parallel(zeros_mixed.data(), p_any.data(), d);
        cpu::all_f32_parallel(x.data(), p_all.data(), d);
        test::require(s_any == p_any && s_all == p_all, "any/all parallel " + to_string(c.shape));
    }
    cpu::set_max_threads(original);
}

// simd_exp.hpp: within 2 ulp of std::exp over the useful range, the scalar twin equal to the vector
// version bit for bit, and the ends (0 below -87.3, inf above 88.7, NaN kept).
void test_simd_exp() {
    std::vector<float> xs;
    for (float v = -87.0f; v < 88.0f; v += 0.0137f) {
        xs.push_back(v);
    }
    for (float v : {0.0f, -0.0f, 1e-8f, -1e-8f, 0.5f, -0.5f}) {
        xs.push_back(v);
    }
    for (float v : xs) {
        const float got = cpu::simd::exp_scalar(v);
        const float want = std::exp(v);
        const double ulp = std::nextafter(want, inf) - want;
        test::require(std::abs(static_cast<double>(got) - want) <= 2.0 * ulp,
                      "exp_scalar(" + std::to_string(v) + ") = " + std::to_string(got) +
                          ", std::exp = " + std::to_string(want));
    }
    test::require(cpu::simd::exp_scalar(-100.0f) == 0.0f && cpu::simd::exp_scalar(-inf) == 0.0f,
                  "exp below the range is 0");
    test::require(cpu::simd::exp_scalar(89.0f) == inf && cpu::simd::exp_scalar(inf) == inf,
                  "exp above the range is inf");
    test::require(std::isnan(cpu::simd::exp_scalar(nan)), "exp of NaN is NaN");
#ifdef MENSURFLOW_EXP_AVX2
    if (cpu::simd::exp_avx2_available()) {
        xs.insert(xs.end(), {-100.0f, -inf, 89.0f, inf, nan, -87.33f, 88.72f});
        while (xs.size() % 8 != 0) {
            xs.push_back(1.0f);
        }
        std::vector<float> vec(xs.size());
        for (std::size_t k = 0; k < xs.size(); k += 8) {
            vector_exp8(xs.data() + k, vec.data() + k);
        }
        for (std::size_t k = 0; k < xs.size(); ++k) {
            const float s = cpu::simd::exp_scalar(xs[k]);
            test::require(std::memcmp(&s, &vec[k], sizeof s) == 0,
                          "vector and scalar exp differ at " + std::to_string(xs[k]));
        }
    }
#endif
}

void test_views_and_errors() {
    const auto x = test::random_values(12, 3);
    const Tensor t = Tensor::from_vector(x, {3, 4}).transpose(0, 1); // [4, 3] view
    test::require_close(norm(t, 2.0, 0).to_vector<float>(),
                        norm(t.contiguous(), 2.0, 0).to_vector<float>(), 0, 0, "norm of a view");
    test::require_close(cumsum(t, 1).to_vector<float>(),
                        cumsum(t.contiguous(), 1).to_vector<float>(), 0, 0, "cumsum of a view");

    using E = std::invalid_argument;
    const Tensor a = Tensor::ones({2, 3});
    test::require_throws<E>([&] { sum_of_squares(a, 2); }, "axis out of range");
    test::require_throws<E>([&] { logsumexp(a, -3); }, "negative axis out of range");
    test::require_throws<E>([&] { norm(a, 0.0, 1); }, "p = 0");
    test::require_throws<E>([&] { norm(a, -1.0); }, "negative p");
    test::require_throws<E>([&] { normalize(a, 2.0, 1, -1.0); }, "negative eps");
    test::require_throws<E>([&] { cumsum(Tensor::ones({}), 0); }, "cumsum of a scalar");
    test::require_throws<E>([&] { any(Tensor::zeros({2}, DType::I64)); }, "any of I64");
    test::require_throws<E>([&] { logsumexp_backward(Tensor::ones({3}), a, 1); },
                            "logsumexp_backward with a wrong gradient shape");
}

} // namespace

int main() {
    return test::run("axis_reductions_test", [] {
        test_parallel();
        test_against_reference();
        test_normalize_finite_differences();
        test_whole_tensor();
        test_special_values();
        test_simd_exp();
        test_views_and_errors();
    });
}
