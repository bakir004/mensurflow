// Tests the autograd graph itself: an intermediate tensor used by several later ops (x * x, a
// residual connection, a diamond of views) must pass the sum of all its gradients upstream, which
// needs backward in topological order. Also: long chains (no recursion), branches that need no
// gradient, repeated passes accumulating into leaves, the gelu / silu nodes against their
// backward kernels and finite differences, and (2026-12-01 plan) the leaky_relu / elu / softplus
// backward kernels and nodes against their formulas, finite differences and PyTorch's gradients
// (tests/reference/shape_nd_torch.hpp).
#include "backends/cpu/threads.hpp"
#include "gradient_check.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/shape_nd_torch.hpp"
#include "test_util.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mensurflow;

namespace {

Tensor leaf(const std::vector<float>& values, Shape shape) {
    Tensor t = Tensor::from_vector(values, std::move(shape));
    t.set_requires_grad();
    return t;
}

// h = exp(x) is an intermediate tensor; loss = sum(h * h) uses it twice, so dloss/dh = 2h and
// dloss/dx = 2 exp(2x). Backward without topological order passed only the first h gradient on and
// gave exp(2x), half the answer.
void test_intermediate_used_twice() {
    const std::vector<float> values{-1.0f, 0.0f, 0.5f, 1.25f};
    Tensor x = leaf(values, {4});
    const Tensor h = exp(x);
    sum(mul(h, h)).backward();
    std::vector<double> want;
    for (const float v : values) {
        want.push_back(2.0 * std::exp(2.0 * v));
    }
    test::require_close(x.grad().to_vector<float>(), want, 1e-6, 1e-5, "x * x through exp");
    // The intermediate itself holds the full gradient 2h too.
    std::vector<double> want_h;
    for (const float v : values) {
        want_h.push_back(2.0 * std::exp(static_cast<double>(v)));
    }
    test::require_close(h.grad().to_vector<float>(), want_h, 1e-6, 1e-5, "gradient of h");
}

// A residual block: h = tanh(x W); y = h + relu(h) * s; loss = sum(y * t). h feeds two branches
// of different length, so its node must wait for the longer one. Checked against finite
// differences of the same expression.
void test_residual_connection() {
    const std::vector<float> xv = test::random_values(2 * 3, 1);
    const std::vector<float> wv = test::random_values(3 * 3, 2);
    const std::vector<float> sv = test::random_values(3, 3, 0.5f, 1.5f);
    const std::vector<float> tv = test::random_values(2 * 3, 4);
    auto forward = [&](const std::vector<float>& x_values, const std::vector<float>& w_values,
                       bool record) {
        Tensor x = Tensor::from_vector(x_values, {2, 3});
        Tensor w = Tensor::from_vector(w_values, {3, 3});
        if (record) {
            x.set_requires_grad();
            w.set_requires_grad();
        }
        const Tensor h = tanh(matmul(x, w));
        const Tensor y = add(h, mul(relu(h), Tensor::from_vector(sv, {3})));
        return std::vector<Tensor>{sum(mul(y, Tensor::from_vector(tv, {2, 3}))), x, w};
    };
    const auto graph = forward(xv, wv, true);
    graph[0].backward();
    const auto loss_of_x = [&](const std::vector<float>& x) {
        return std::vector<float>{forward(x, wv, false)[0].item<float>()};
    };
    const auto loss_of_w = [&](const std::vector<float>& w) {
        return std::vector<float>{forward(xv, w, false)[0].item<float>()};
    };
    test::require_close(graph[1].grad().to_vector<float>(),
                        test::numeric_gradient(loss_of_x, xv, {1.0f}, 1e-3f), 2e-3, 2e-3,
                        "residual dx");
    test::require_close(graph[2].grad().to_vector<float>(),
                        test::numeric_gradient(loss_of_w, wv, {1.0f}, 1e-3f), 2e-3, 2e-3,
                        "residual dw");
}

// A diamond of views: v = x.view({2, 2}) feeds both v.transpose(0, 1) and v; each element of x
// gets one gradient from each branch.
void test_diamond_of_views() {
    Tensor x = leaf({1.0f, 2.0f, 3.0f, 4.0f}, {4});
    const Tensor v = x.view({2, 2});
    const Tensor weights = Tensor::from_vector(std::vector<float>{1, 10, 100, 1000}, {2, 2});
    sum(mul(add(v.transpose(0, 1), v), weights)).backward();
    // d/dv[i][j] = w[i][j] + w[j][i]
    test::require(x.grad().to_vector<float>() == std::vector<float>{2, 110, 110, 2000},
                  "diamond of views");
}

// The same leaf reached through several paths, and an op that uses one tensor as both inputs.
void test_shared_leaf_and_self_product() {
    Tensor x = leaf({3.0f, -2.0f}, {2});
    sum(add(mul(x, x), x)).backward(); // 2x + 1
    test::require(x.grad().to_vector<float>() == std::vector<float>{7, -3}, "x * x + x");
}

// 20000 ops in a chain: the pass walks the graph with an explicit stack, so the depth does not
// grow the call stack.
void test_long_chain() {
    Tensor x = leaf({1.0f, 2.0f}, {2});
    const Tensor step = Tensor::from_vector(std::vector<float>{0.5f, 0.5f}, {2});
    Tensor h = x;
    for (int i = 0; i < 20000; ++i) {
        h = add(h, step);
    }
    sum(mul(h, h)).backward(); // 2 (x + 10000)
    test::require(x.grad().to_vector<float>() == std::vector<float>{20002, 20004}, "long chain");
}

// A branch through a tensor that does not need a gradient is skipped, and its leaf gets nothing.
void test_branch_without_gradient() {
    Tensor x = leaf({1.0f, 2.0f}, {2});
    const Tensor constant = Tensor::from_vector(std::vector<float>{4.0f, 5.0f}, {2});
    const Tensor unused = exp(constant); // no node: constant does not require a gradient
    sum(mul(add(x, unused), x)).backward();
    // d/dx (x^2 + x e^c) = 2x + e^c
    test::require_close(x.grad().to_vector<float>(),
                        std::vector<double>{2.0 + std::exp(4.0), 4.0 + std::exp(5.0)}, 1e-4, 1e-6,
                        "branch without gradient");
    test::require(!constant.requires_grad() && !constant.has_grad(), "constant stays untouched");
}

// Two passes over two graphs add into the leaf's gradient; a used graph cannot run again through
// its nodes (they are released), but the leaf keeps what it has.
void test_repeated_passes_accumulate() {
    Tensor x = leaf({1.0f, -1.0f}, {2});
    sum(mul(x, x)).backward();
    const Tensor h = exp(x);
    sum(add(h, h)).backward();
    test::require_close(x.grad().to_vector<float>(),
                        std::vector<double>{2.0 + 2.0 * std::exp(1.0), -2.0 + 2.0 * std::exp(-1.0)},
                        1e-6, 1e-6, "two passes accumulate");
}

// gelu (exact and tanh) and silu record nodes that run gelu_backward / silu_backward: the same
// values as the explicit backward calls, and close to finite differences.
void test_gelu_silu_nodes() {
    const std::int64_t n = 70000; // above the elementwise cutoff, so the kernel runs in parallel
    const std::vector<float> values = test::random_values(n, 7, -6.0f, 6.0f);
    const std::vector<float> weights = test::random_values(n, 8);
    const Tensor w = Tensor::from_vector(weights, {n});
    for (const int variant : {0, 1, 2}) {
        const std::string name = variant == 2 ? "silu" : (variant == 1 ? "gelu tanh" : "gelu");
        Tensor x = leaf(values, {n});
        const auto apply = [variant](const Tensor& input) {
            return variant == 2 ? silu(input) : gelu(input, variant == 1);
        };
        sum(mul(apply(x), w)).backward();
        const Tensor expected =
            variant == 2 ? silu_backward(x, w) : gelu_backward(x, w, variant == 1);
        test::require(test::matches_f32(x.grad().to_vector<float>(), expected.to_vector<float>()),
                      name + " node matches its backward kernel");

        const std::vector<float> small(values.begin(), values.begin() + 64);
        const std::vector<float> small_weights(weights.begin(), weights.begin() + 64);
        Tensor y = leaf(small, {64});
        sum(mul(apply(y), Tensor::from_vector(small_weights, {64}))).backward();
        const auto numeric = test::numeric_gradient(
            [&](const std::vector<float>& v) {
                return apply(Tensor::from_vector(v, {64})).to_vector<float>();
            },
            small, small_weights, 1e-2f);
        test::require_close(y.grad().to_vector<float>(), numeric, 2e-3, 2e-3,
                            name + " finite differences");
    }
}

// leaky_relu, elu and softplus record nodes that run their backward kernels: the same bits as the
// explicit calls at every thread count, the derivative formulas (computed here in double),
// finite differences away from the kinks, and torch's gradients at the kinks, NaN and infinities.
void test_leaky_elu_softplus_nodes() {
    namespace cpu = mensurflow::cpu;
    const int all_threads = cpu::max_threads();
    const std::int64_t n = 70000; // above the elementwise cutoff, so the kernels run in parallel
    const std::vector<float> values = test::random_values(n, 9, -6.0f, 6.0f);
    const std::vector<float> weights = test::random_values(n, 10);
    const Tensor w = Tensor::from_vector(weights, {n});
    const float slope = 0.1f, alpha = 1.5f, beta = 2.0f, threshold = 1.0f;
    const auto forward = [&](int variant, const Tensor& input) {
        return variant == 0 ? leaky_relu(input, slope)
                            : (variant == 1 ? elu(input, alpha) : softplus(input, beta, threshold));
    };
    const auto backward = [&](int variant, const Tensor& input, const Tensor& gradient) {
        return variant == 0 ? leaky_relu_backward(input, gradient, slope)
                            : (variant == 1 ? elu_backward(input, gradient, alpha)
                                            : softplus_backward(input, gradient, beta, threshold));
    };
    const auto derivative = [&](int variant, double v) {
        if (variant == 0) {
            return v > 0.0 ? 1.0 : static_cast<double>(slope);
        }
        if (variant == 1) {
            return v <= 0.0 ? alpha * std::exp(v) : 1.0;
        }
        return beta * v > threshold ? 1.0 : 1.0 / (1.0 + std::exp(-beta * v));
    };
    for (const int variant : {0, 1, 2}) {
        const std::string name = variant == 0 ? "leaky_relu" : (variant == 1 ? "elu" : "softplus");
        Tensor x = leaf(values, {n});
        sum(mul(forward(variant, x), w)).backward();
        const std::vector<float> explicit_call = backward(variant, x, w).to_vector<float>();
        test::require(test::matches_f32(x.grad().to_vector<float>(), explicit_call),
                      name + " node matches its backward kernel");
        for (const int threads : {1, 2, 3}) {
            cpu::set_max_threads(threads);
            test::require(
                test::matches_f32(backward(variant, x, w).to_vector<float>(), explicit_call),
                name + " backward threads=" + std::to_string(threads));
        }
        cpu::set_max_threads(all_threads);
        std::vector<double> want(static_cast<std::size_t>(n));
        for (std::size_t i = 0; i < want.size(); ++i) {
            want[i] = derivative(variant, values[i]) * weights[i];
        }
        test::require_close(explicit_call, want, 1e-6, 1e-5, name + " formula");

        // Finite differences on values away from the kinks (0, and softplus's threshold 0.5).
        std::vector<float> small, small_weights;
        for (std::size_t i = 0; small.size() < 64; ++i) {
            if (std::abs(values[i]) > 0.05f && std::abs(values[i] - 0.5f) > 0.05f) {
                small.push_back(values[i]);
                small_weights.push_back(weights[i]);
            }
        }
        Tensor y = leaf(small, {64});
        sum(mul(forward(variant, y), Tensor::from_vector(small_weights, {64}))).backward();
        const auto numeric = test::numeric_gradient(
            [&](const std::vector<float>& v) {
                return forward(variant, Tensor::from_vector(v, {64})).to_vector<float>();
            },
            small, small_weights, 1e-2f);
        test::require_close(y.grad().to_vector<float>(), numeric, 2e-3, 2e-3,
                            name + " finite differences");
    }
    // torch at 0, -0, the softplus threshold, NaN and both infinities.
    namespace tr = torch_nd_reference;
    const auto count = static_cast<std::int64_t>(tr::act_x.size());
    const std::vector<const std::vector<float>*> answers{&tr::leaky_relu_grad, &tr::elu_grad,
                                                         &tr::softplus_grad};
    for (const int variant : {0, 1, 2}) {
        Tensor x = leaf(tr::act_x, {count});
        sum(mul(forward(variant, x), Tensor::from_vector(tr::act_upstream, {count}))).backward();
        test::require_close(x.grad().to_vector<float>(),
                            *answers[static_cast<std::size_t>(variant)], 1e-6, 1e-6,
                            "activation gradient " + std::to_string(variant) + " vs torch");
    }
    test::require_throws<std::invalid_argument>([&] { (void)softplus_backward(w, w, 0.0f); },
                                                "softplus_backward with beta 0");
}

} // namespace

int main() {
    int failed = 0;
    failed += test::run("intermediate used twice", test_intermediate_used_twice);
    failed += test::run("residual connection", test_residual_connection);
    failed += test::run("diamond of views", test_diamond_of_views);
    failed += test::run("shared leaf and self product", test_shared_leaf_and_self_product);
    failed += test::run("long chain", test_long_chain);
    failed += test::run("branch without gradient", test_branch_without_gradient);
    failed += test::run("repeated passes accumulate", test_repeated_passes_accumulate);
    failed += test::run("gelu and silu nodes", test_gelu_silu_nodes);
    failed += test::run("leaky_relu, elu and softplus nodes", test_leaky_elu_softplus_nodes);
    return failed == 0 ? 0 : 1;
}
