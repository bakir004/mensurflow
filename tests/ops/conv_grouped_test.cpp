// conv2d with dilation and groups (general and depthwise paths), conv1d and conv_transpose2d:
// against the direct double references in tests/reference/conv_general.hpp, hand-computed values,
// autograd for x, weight and bias, the sequential versus parallel kernels at several thread counts
// (both parallel strategies), and errors.
#include "backends/cpu/ops/conv/conv2d_grouped.hpp"
#include "backends/cpu/threads.hpp"
#include "gradient_check.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/conv_general.hpp"
#include "test_util.hpp"

#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mensurflow;

namespace {

Shape x_shape(const reference::ConvConfig& c) { return {c.n, c.c_in, c.h, c.w}; }
Shape w_shape(const reference::ConvConfig& c) {
    return {c.c_out, c.c_in / c.groups, c.kh, c.kw};
}
Shape y_shape(const reference::ConvConfig& c) { return {c.n, c.c_out, c.h_out(), c.w_out()}; }

std::string describe(const reference::ConvConfig& c) {
    return "conv n" + std::to_string(c.n) + " c" + std::to_string(c.c_in) + ">" +
           std::to_string(c.c_out) + " " + std::to_string(c.h) + "x" + std::to_string(c.w) +
           " k" + std::to_string(c.kh) + "x" + std::to_string(c.kw) + " s" +
           std::to_string(c.stride_h) + "," + std::to_string(c.stride_w) + " p" +
           std::to_string(c.pad_h) + "," + std::to_string(c.pad_w) + " d" +
           std::to_string(c.dil_h) + "," + std::to_string(c.dil_w) + " g" +
           std::to_string(c.groups);
}

std::vector<reference::ConvConfig> configs() {
    using C = reference::ConvConfig;
    return {
        // n, c_in, h, w, c_out, kh, kw, sh, sw, ph, pw, dh, dw, groups
        C{2, 3, 9, 8, 4, 3, 3, 1, 1, 1, 1, 2, 2, 1},   // dilation only
        C{2, 4, 7, 7, 6, 3, 3, 1, 1, 1, 1, 1, 1, 2},   // groups only
        C{1, 6, 11, 10, 9, 3, 2, 2, 1, 2, 1, 2, 3, 3}, // both, uneven
        C{2, 4, 8, 8, 4, 3, 3, 1, 1, 1, 1, 1, 1, 4},   // depthwise
        C{3, 4, 9, 7, 8, 3, 3, 2, 2, 1, 1, 1, 1, 4},   // depthwise, multiplier 2, stride 2
        C{2, 3, 10, 12, 6, 5, 3, 1, 2, 4, 1, 2, 1, 3}, // depthwise, dilation, wide padding
        C{1, 8, 6, 6, 8, 1, 1, 1, 1, 0, 0, 1, 1, 2},   // grouped 1x1
        C{2, 3, 6, 5, 2, 3, 3, 1, 1, 1, 1, 1, 1, 1},   // plain: the tuned kernels
    };
}

void test_against_reference() {
    std::uint32_t seed = 1;
    for (const auto& c : configs()) {
        const std::string label = describe(c);
        const auto x = test::random_values(numel(x_shape(c)), seed++);
        const auto w = test::random_values(numel(w_shape(c)), seed++);
        const auto b = test::random_values(c.c_out, seed++);
        const auto gy = test::random_values(numel(y_shape(c)), seed++);
        const Tensor tx = Tensor::from_vector(x, x_shape(c));
        const Tensor tw = Tensor::from_vector(w, w_shape(c));
        const Tensor tb = Tensor::from_vector(b, {c.c_out});
        const Size2d stride{c.stride_h, c.stride_w}, padding{c.pad_h, c.pad_w},
            dilation{c.dil_h, c.dil_w};

        const Tensor y = conv2d(tx, tw, &tb, stride, padding, dilation, c.groups);
        test::require(y.shape() == y_shape(c), label + ": shape");
        test::require_close(y.to_vector<float>(), reference::conv(x, w, &b, c), 1e-5, 1e-5,
                            label + ": forward");
        const auto want_gx = reference::conv_backward_data(gy, w, c);
        const auto want_gw = reference::conv_backward_weight(gy, x, c);
        const Tensor tgy = Tensor::from_vector(gy, y_shape(c));
        test::require_close(conv2d_backward_data(tgy, tw, x_shape(c), stride, padding, dilation,
                                                 c.groups)
                                .to_vector<float>(),
                            want_gx, 1e-5, 1e-5, label + ": backward data");
        test::require_close(conv2d_backward_weight(tgy, tx, w_shape(c), stride, padding, dilation,
                                                   c.groups)
                                .to_vector<float>(),
                            want_gw, 1e-4, 1e-5, label + ": backward weight");

        Tensor lx = Tensor::from_vector(x, x_shape(c));
        Tensor lw = Tensor::from_vector(w, w_shape(c));
        Tensor lb = Tensor::from_vector(b, {c.c_out});
        lx.set_requires_grad();
        lw.set_requires_grad();
        lb.set_requires_grad();
        test::weighted_loss(conv2d(lx, lw, &lb, stride, padding, dilation, c.groups), gy)
            .backward();
        test::require_close(lx.grad().to_vector<float>(), want_gx, 1e-5, 1e-5,
                            label + ": autograd x");
        test::require_close(lw.grad().to_vector<float>(), want_gw, 1e-4, 1e-5,
                            label + ": autograd weight");
        std::vector<double> want_gb(static_cast<std::size_t>(c.c_out), 0.0);
        for (std::size_t k = 0; k < gy.size(); ++k) {
            want_gb[(k / static_cast<std::size_t>(c.h_out() * c.w_out())) %
                    static_cast<std::size_t>(c.c_out)] += gy[k];
        }
        test::require_close(lb.grad().to_vector<float>(), want_gb, 1e-5, 1e-5,
                            label + ": autograd bias");
    }
}

// The kernels directly at several thread counts: the parallel version must give the sequential
// bits, through both the (image, group)-parallel path and the parallel-GEMM path.
void test_parallel() {
    using C = reference::ConvConfig;
    const int original = cpu::max_threads();
    const std::vector<C> cases = {
        C{16, 8, 14, 14, 16, 3, 3, 1, 1, 2, 2, 2, 2, 2},  // many (image, group) pairs
        C{1, 64, 20, 20, 64, 3, 3, 1, 1, 1, 1, 2, 2, 2},  // one image, 2 groups: parallel GEMM
        C{2, 32, 28, 28, 32, 3, 3, 1, 1, 1, 1, 1, 1, 32}, // depthwise
        C{1, 16, 15, 17, 32, 5, 5, 2, 2, 2, 2, 1, 1, 16}, // depthwise, multiplier 2
    };
    for (const C& c : cases) {
        const cpu::GroupedConvShape s{c.n,     c.c_in,   c.h,      c.w,     c.c_out, c.kh,
                                      c.kw,    c.stride_h, c.stride_w, c.pad_h, c.pad_w, c.dil_h,
                                      c.dil_w, c.groups, c.h_out(), c.w_out()};
        const auto x = test::random_values(numel(x_shape(c)), 31);
        const auto w = test::random_values(numel(w_shape(c)), 32);
        const auto b = test::random_values(c.c_out, 33);
        const auto gy = test::random_values(numel(y_shape(c)), 34);
        std::vector<float> y(gy.size()), gx(x.size()), gw(w.size());
        cpu::set_max_threads(1);
        cpu::conv2d_grouped_f32_sequential(x.data(), w.data(), b.data(), y.data(), s);
        cpu::conv2d_grouped_backward_data_f32_sequential(gy.data(), w.data(), gx.data(), s);
        cpu::conv2d_grouped_backward_weight_f32_sequential(gy.data(), x.data(), gw.data(), s);
        test::require_close(y, reference::conv(x, w, &b, c), 1e-4, 1e-4,
                            describe(c) + ": sequential forward");
        for (int threads : {2, 5, 12, 24}) {
            cpu::set_max_threads(threads);
            const std::string label = describe(c) + " at " + std::to_string(threads) + " threads";
            std::vector<float> py(y.size()), pgx(gx.size()), pgw(gw.size());
            cpu::conv2d_grouped_f32_parallel(x.data(), w.data(), b.data(), py.data(), s);
            cpu::conv2d_grouped_backward_data_f32_parallel(gy.data(), w.data(), pgx.data(), s);
            cpu::conv2d_grouped_backward_weight_f32_parallel(gy.data(), x.data(), pgw.data(), s);
            test::require_close(py, y, 0, 0, label + ": forward");
            test::require_close(pgx, gx, 0, 0, label + ": backward data");
            test::require_close(pgw, gw, 0, 0, label + ": backward weight");
        }
    }
    cpu::set_max_threads(original);
}

void test_conv1d() {
    // [N, C, L] with stride 2, padding 2, dilation 2, groups 2.
    const reference::ConvConfig c{2, 4, 1, 19, 6, 1, 3, 1, 2, 0, 2, 1, 2, 2};
    const auto x = test::random_values(2 * 4 * 19, 41);
    const auto w = test::random_values(6 * 2 * 3, 42);
    const auto b = test::random_values(6, 43);
    const Tensor y = conv1d(Tensor::from_vector(x, {2, 4, 19}), Tensor::from_vector(w, {6, 2, 3}),
                            nullptr, 2, 2, 2, 2);
    test::require(y.shape() == (Shape{2, 6, c.w_out()}), "conv1d shape");
    test::require_close(y.to_vector<float>(), reference::conv(x, w, nullptr, c), 1e-5, 1e-5,
                        "conv1d forward");
    // Autograd through the views.
    Tensor lx = Tensor::from_vector(x, {2, 4, 19});
    Tensor lw = Tensor::from_vector(w, {6, 2, 3});
    Tensor lb = Tensor::from_vector(b, {6});
    lx.set_requires_grad();
    lw.set_requires_grad();
    lb.set_requires_grad();
    const auto gy = test::random_values(y.numel(), 44);
    test::weighted_loss(conv1d(lx, lw, &lb, 2, 2, 2, 2), gy).backward();
    test::require_close(lx.grad().to_vector<float>(), reference::conv_backward_data(gy, w, c),
                        1e-5, 1e-5, "conv1d autograd x");
    test::require_close(lw.grad().to_vector<float>(), reference::conv_backward_weight(gy, x, c),
                        1e-5, 1e-5, "conv1d autograd weight");
    // Causal convolution (Mamba-style): pad K - 1 on both sides, keep the first L outputs.
    const Tensor causal =
        conv1d(Tensor::from_vector(x, {2, 4, 19}),
               Tensor::from_vector(std::vector<float>(w.begin(), w.begin() + 12), {4, 1, 3}),
               nullptr, 1, 2, 1, 4);
    test::require(causal.shape() == (Shape{2, 4, 21}), "depthwise causal conv1d shape");
}

void test_conv_transpose2d() {
    const Tensor x = Tensor::from_vector(std::vector<float>{1, 2, 3, 4}, {1, 1, 2, 2});
    const Tensor ones = Tensor::ones({1, 1, 2, 2});
    test::require_close(conv_transpose2d(x, ones).to_vector<float>(),
                        std::vector<float>{1, 3, 2, 4, 10, 6, 3, 7, 4}, 0, 0,
                        "conv_transpose2d stride 1");
    test::require_close(conv_transpose2d(x, ones, nullptr, {2, 2}).to_vector<float>(),
                        std::vector<float>{1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4}, 0, 0,
                        "conv_transpose2d stride 2");
    const Tensor padded = conv_transpose2d(x, ones, nullptr, {2, 2}, {0, 0}, {1, 1});
    test::require(padded.shape() == (Shape{1, 1, 5, 5}) && padded.to_vector<float>()[24] == 0.0f,
                  "output_padding adds a zero row and column");

    // General case against the reference: transpose of the convolution that maps the output
    // shape back to x's shape.
    // Transposed conv: x [2, 6, 5, 4], weight [6, 2, 3, 3], groups 3 -> C_out 6.
    const std::int64_t n = 2, c_in = 6, h = 5, w = 4, groups = 3, k = 3;
    const Size2d stride{2, 1}, padding{1, 1}, out_pad{1, 0}, dilation{1, 2};
    const std::int64_t h_out = (h - 1) * 2 - 2 + 1 * (k - 1) + 1 + 1;
    const std::int64_t w_out = (w - 1) * 1 - 2 + 2 * (k - 1) + 0 + 1;
    const reference::ConvConfig fwd{n, 6, h_out, w_out, c_in, k, k, 2, 1, 1, 1, 1, 2, groups};
    test::require(fwd.h_out() == h && fwd.w_out() == w, "test setup: shapes agree");
    const auto xv = test::random_values(n * c_in * h * w, 51);
    const auto wv = test::random_values(c_in * 2 * k * k, 52);
    const auto bv = test::random_values(6, 53);
    const Tensor tx = Tensor::from_vector(xv, {n, c_in, h, w});
    const Tensor tw = Tensor::from_vector(wv, {c_in, 2, k, k});
    const Tensor tb = Tensor::from_vector(bv, {6});
    const Tensor y = conv_transpose2d(tx, tw, &tb, stride, padding, out_pad, dilation, groups);
    test::require(y.shape() == (Shape{n, 6, h_out, w_out}), "conv_transpose2d shape");
    auto want = reference::conv_backward_data(xv, wv, fwd);
    for (std::size_t q = 0; q < want.size(); ++q) {
        want[q] += bv[(q / static_cast<std::size_t>(h_out * w_out)) % 6];
    }
    test::require_close(y.to_vector<float>(), want, 1e-5, 1e-5, "conv_transpose2d forward");

    // Autograd: x and weight against finite differences of the forward, bias = sum of gradients.
    const auto gy = test::random_values(y.numel(), 54);
    Tensor lx = Tensor::from_vector(xv, {n, c_in, h, w});
    Tensor lw = Tensor::from_vector(wv, {c_in, 2, k, k});
    Tensor lb = Tensor::from_vector(bv, {6});
    lx.set_requires_grad();
    lw.set_requires_grad();
    lb.set_requires_grad();
    test::weighted_loss(conv_transpose2d(lx, lw, &lb, stride, padding, out_pad, dilation, groups),
                        gy)
        .backward();
    test::require_close(lx.grad().to_vector<float>(), reference::conv(gy, wv, nullptr, fwd), 1e-4,
                        1e-4, "conv_transpose2d autograd x");
    const auto numeric_w = test::numeric_gradient(
        [&](const std::vector<float>& v) {
            return conv_transpose2d(tx, Tensor::from_vector(v, {c_in, 2, k, k}), &tb, stride,
                                    padding, out_pad, dilation, groups)
                .to_vector<float>();
        },
        wv, gy, 1e-2f);
    test::require_close(lw.grad().to_vector<float>(), numeric_w, 1e-2, 1e-3,
                        "conv_transpose2d autograd weight");
    std::vector<double> want_gb(6, 0.0);
    for (std::size_t q = 0; q < gy.size(); ++q) {
        want_gb[(q / static_cast<std::size_t>(h_out * w_out)) % 6] += gy[q];
    }
    test::require_close(lb.grad().to_vector<float>(), want_gb, 1e-5, 1e-5,
                        "conv_transpose2d autograd bias");
}

// An infinity in the input must reach only the weight gradients of the taps that read it: the
// vectorized kernels read past the end of a row (other rows' cells) in their last chunk and must
// not let those cells in, not even multiplied by 0 (inf * 0 = NaN).
void test_infinity_in_input() {
    const float inf = std::numeric_limits<float>::infinity();
    for (std::int64_t stride : {1, 2}) {
        for (std::int64_t groups : {2, 4}) { // depthwise (groups == C_in) and grouped
            const reference::ConvConfig c{1, 4, 9, 10, 4, 3, 3, stride, stride, 1, 1, 1, 1, groups};
            auto x = test::random_values(numel(x_shape(c)), 61);
            x[0] = inf;                                                    // corner of plane 0
            x[static_cast<std::size_t>((1 * 9 + 4) * 10 + 9)] = -inf;      // right edge of plane 1
            x[static_cast<std::size_t>(((3 * 9) + 8) * 10 + 9)] = inf;     // last cell of plane 3
            const auto gy = test::random_values(numel(y_shape(c)), 62);
            const Tensor gw = conv2d_backward_weight(Tensor::from_vector(gy, y_shape(c)),
                                                     Tensor::from_vector(x, x_shape(c)),
                                                     w_shape(c), {stride, stride}, {1, 1}, {1, 1},
                                                     groups);
            test::require_close(gw.to_vector<float>(), reference::conv_backward_weight(gy, x, c),
                                1e-4, 1e-4,
                                "inf input, stride " + std::to_string(stride) + " groups " +
                                    std::to_string(groups));
        }
    }
}

void test_conv_transpose1d() {
    for (int groups : {1, 2, 4}) {
        const int n = 2, ci = 4, co = groups * 3, len = 5, kernel = 3, stride = 2, pad = 1, dil = 2;
        const int out = (len - 1) * stride - 2 * pad + dil * (kernel - 1) + 2;
        const auto xv = test::random_values(n * ci * len, 101);
        const auto wv = test::random_values(ci * (co / groups) * kernel, 102);
        const auto bv = test::random_values(co, 103);
        auto x = Tensor::from_vector(xv, {n, ci, len});
        auto w = Tensor::from_vector(wv, {ci, co / groups, kernel});
        auto b = Tensor::from_vector(bv, {co});
        // Independent scatter reference, in double, including bias-only padding positions.
        std::vector<double> expected(n * co * out);
        for (int batch = 0; batch < n; ++batch)
            for (int oc = 0; oc < co; ++oc)
                for (int p = 0; p < out; ++p)
                    expected[(batch * co + oc) * out + p] = bv[oc];
        for (int batch = 0; batch < n; ++batch)
            for (int ic = 0; ic < ci; ++ic)
                for (int p = 0; p < len; ++p)
                    for (int oc = 0; oc < co / groups; ++oc)
                        for (int k = 0; k < kernel; ++k) {
                            const int q = p * stride - pad + k * dil;
                            const int channel = (ic / (ci / groups)) * (co / groups) + oc;
                            if (q >= 0 && q < out)
                                expected[(batch * co + channel) * out + q] +=
                                    double(xv[(batch * ci + ic) * len + p]) *
                                    wv[(ic * (co / groups) + oc) * kernel + k];
                        }
        for (int threads : {1, 2, 12, 24}) {
            mensurflow::cpu::set_max_threads(threads);
            const auto y = conv_transpose1d(x, w, &b, stride, pad, 1, dil, groups);
            test::require(y.shape() == Shape({n, co, out}), "transpose1d shape");
            test::require_close(y.to_vector<float>(), expected, 1e-5, 1e-5,
                                "transpose1d reference");
        }
        std::vector<Tensor> args{x, w, b};
        for (int parameter = 0; parameter < 3; ++parameter) {
            auto tracked = args;
            const auto values = args[parameter].to_vector<float>();
            tracked[parameter] = Tensor::from_vector(values, args[parameter].shape());
            tracked[parameter].set_requires_grad(true);
            auto forward = [&](const std::vector<Tensor>& a) {
                return conv_transpose1d(a[0], a[1], &a[2], stride, pad, 1, dil, groups);
            };
            const auto weights = test::random_values(n * co * out, 104);
            test::weighted_loss(forward(tracked), weights).backward();
            const auto numeric = test::numeric_gradient(
                [&](const std::vector<float>& v) {
                    auto changed = args;
                    changed[parameter] = Tensor::from_vector(v, args[parameter].shape());
                    return forward(changed).to_vector<float>();
                },
                values, weights, 1e-3f);
            test::require_close(tracked[parameter].grad().to_vector<float>(), numeric, 2e-3, 3e-3,
                                "transpose1d gradient");
        }
        auto xs = x.transpose(1, 2).contiguous().transpose(1, 2);
        test::require_close(
            conv_transpose1d(xs, w, nullptr, stride, pad, 1, dil, groups).to_vector<float>(),
            conv_transpose1d(x, w, nullptr, stride, pad, 1, dil, groups).to_vector<float>(), 1e-5,
            1e-5, "transpose1d strided no bias");
    }
    test::require_throws<std::invalid_argument>(
        [] {
            conv_transpose1d(Tensor::ones({1, 2, 3}), Tensor::ones({2, 1, 3}), nullptr, 2, 0, 2);
        },
        "transpose1d output padding");
    test::require_throws<std::invalid_argument>(
        [] { conv_transpose1d(Tensor::ones({1, 2, 3, 4}), Tensor::ones({2, 1, 3})); },
        "transpose1d rank");
}

void test_errors() {
    using E = std::invalid_argument;
    const Tensor x = Tensor::ones({1, 4, 6, 6});
    test::require_throws<E>([&] { conv2d(x, Tensor::ones({4, 2, 3, 3}), nullptr, {1, 1}, {0, 0},
                                         {1, 1}, 3); },
                            "groups does not divide the channels");
    test::require_throws<E>([&] { conv2d(x, Tensor::ones({4, 3, 3, 3}), nullptr, {1, 1}, {0, 0},
                                         {1, 1}, 2); },
                            "weight channels per group wrong");
    test::require_throws<E>([&] { conv2d(x, Tensor::ones({4, 4, 3, 3}), nullptr, {1, 1}, {0, 0},
                                         {0, 1}, 1); },
                            "dilation 0");
    test::require_throws<E>([&] { conv2d(x, Tensor::ones({4, 4, 3, 3}), nullptr, {1, 1}, {0, 0},
                                         {4, 4}, 1); },
                            "dilated kernel larger than the input");
    test::require_throws<E>([&] { conv1d(Tensor::ones({1, 2, 5}), Tensor::ones({2, 2, 3, 1})); },
                            "conv1d with a 4-D weight");
    test::require_throws<E>([&] { conv_transpose2d(x, Tensor::ones({4, 1, 2, 2}), nullptr, {2, 2},
                                                   {0, 0}, {2, 0}); },
                            "output_padding not below the stride");
    test::require_throws<E>([&] { conv_transpose2d(x, Tensor::ones({3, 1, 2, 2})); },
                            "transpose weight with the wrong C_in");
}

} // namespace

int main() {
    return test::run("conv_grouped_test", [] {
        test_against_reference();
        test_parallel();
        test_conv1d();
        test_conv_transpose2d();
        test_conv_transpose1d();
        test_infinity_in_input();
        test_errors();
    });
}
