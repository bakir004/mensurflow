// Elementwise ops on Vars and their gradients. A binary op's inputs may broadcast: the gradient of each is
// summed back to its own shape (sum_to_shape).
#include "autograd/autograd.hpp"

#include <mensurflow/elementwise.hpp>
#include <mensurflow/reduction.hpp>

#include <cmath>

constexpr double pi = 3.14159265358979323846;
constexpr double sqrt1_2 = 0.70710678118654752440; // 1 / sqrt(2)

namespace mensurflow {

static Var unary(const Var& x, Tensor value, GradOp op) { return record(std::move(value), op, {node_of(&x)}); }
static Var binary(const Var& a, const Var& b, Tensor value, GradOp op) {
    return record(std::move(value), op, {node_of(&a), node_of(&b)});
}

Var add(const Var& a, const Var& b) { return binary(a, b, add(value(a), value(b)), GradOp::add); }
Var sub(const Var& a, const Var& b) { return binary(a, b, sub(value(a), value(b)), GradOp::sub); }
Var mul(const Var& a, const Var& b) { return binary(a, b, mul(value(a), value(b)), GradOp::mul); }
Var div(const Var& a, const Var& b) { return binary(a, b, div(value(a), value(b)), GradOp::div); }
Var maximum(const Var& a, const Var& b) { return binary(a, b, maximum(value(a), value(b)), GradOp::maximum); }

Var add(const Var& a, float b) {
    return unary(a, add(value(a), constant_like(value(a), b)), GradOp::add_scalar);
}
Var mul(const Var& a, float b) {
    Var out = unary(a, mul(value(a), constant_like(value(a), b)), GradOp::mul_scalar);
    out.node->f0 = b;
    return out;
}
Var pow(const Var& a, float exponent) {
    Var out = unary(a, pow(value(a), constant_like(value(a), exponent)), GradOp::pow_scalar);
    out.node->f0 = exponent;
    return out;
}

Var neg(const Var& x) { return unary(x, neg(value(x)), GradOp::neg); }
Var exp(const Var& x) { return unary(x, exp(value(x)), GradOp::exp); }
Var log(const Var& x) { return unary(x, log(value(x)), GradOp::log); }
Var sqrt(const Var& x) { return unary(x, sqrt(value(x)), GradOp::sqrt); }
Var rsqrt(const Var& x) { return unary(x, rsqrt(value(x)), GradOp::rsqrt); }
Var square(const Var& x) { return unary(x, square(value(x)), GradOp::square); }
Var abs(const Var& x) { return unary(x, abs(value(x)), GradOp::abs); }
Var sin(const Var& x) { return unary(x, sin(value(x)), GradOp::sin); }
Var cos(const Var& x) { return unary(x, cos(value(x)), GradOp::cos); }
Var tanh(const Var& x) { return unary(x, tanh(value(x)), GradOp::tanh); }
Var sigmoid(const Var& x) { return unary(x, sigmoid(value(x)), GradOp::sigmoid); }
Var relu(const Var& x) { return unary(x, relu(value(x)), GradOp::relu); }
Var silu(const Var& x) { return unary(x, silu(value(x)), GradOp::silu); }

Var leaky_relu(const Var& x, float negative_slope) {
    Var out = unary(x, leaky_relu(value(x), negative_slope), GradOp::leaky_relu);
    out.node->f0 = negative_slope;
    return out;
}
Var gelu(const Var& x, bool approximate) {
    Var out = unary(x, gelu(value(x), approximate), GradOp::gelu);
    out.node->flag = approximate;
    return out;
}
Var softplus(const Var& x, float beta, float threshold) {
    Var out = unary(x, softplus(value(x), beta, threshold), GradOp::softplus);
    out.node->f0 = beta;
    out.node->f1 = threshold;
    return out;
}
Var clamp(const Var& x, float lower, float upper) {
    Var out = unary(x, clamp(value(x), lower, upper), GradOp::clamp);
    out.node->f0 = lower;
    out.node->f1 = upper;
    return out;
}

// d gelu / dx. Exact: Φ(x) + x φ(x). Tanh form: with u = c (x + 0.044715 x³) and t = tanh(u),
// 0.5 (1 + t) + 0.5 x (1 - t²) c (1 + 3·0.044715 x²), c = sqrt(2 / π).
static Tensor gelu_slope(const Tensor& x, bool approximate) {
    auto k = [&](double v) { return constant_like(x, v); };
    if (!approximate) {
        const Tensor cdf = mul(k(0.5), add(k(1), erf(mul(x, k(sqrt1_2)))));
        const Tensor pdf = mul(k(1 / std::sqrt(2 * pi)), exp(mul(k(-0.5), square(x))));
        return add(cdf, mul(x, pdf));
    }
    const double c = std::sqrt(2.0 / pi);
    const Tensor x2 = square(x);
    const Tensor t = tanh(mul(k(c), mul(x, add(k(1), mul(k(0.044715), x2)))));
    const Tensor left = mul(k(0.5), add(k(1), t));
    const Tensor right = mul(mul(k(0.5 * c), x), mul(sub(k(1), square(t)), add(k(1), mul(k(3 * 0.044715), x2))));
    return add(left, right);
}

std::vector<Tensor> elementwise_grads(const Node& n, const Tensor& g) {
    const Tensor& x = n.inputs[0]->value; // a
    const Tensor& y = n.value;
    auto k = [&](double v) { return constant_like(g, v); };
    auto both = [&](const Tensor& ga, const Tensor& gb) -> std::vector<Tensor> {
        return {sum_to_shape(ga, x.shape), sum_to_shape(gb, n.inputs[1]->value.shape)};
    };
    switch (n.op) {
    case GradOp::add:
        return both(g, g);
    case GradOp::sub:
        return both(g, neg(g));
    case GradOp::mul: {
        const Tensor& b = n.inputs[1]->value;
        return both(mul(g, b), mul(g, x));
    }
    case GradOp::div: {
        const Tensor& b = n.inputs[1]->value;
        const Tensor ga = div(g, b);
        return both(ga, neg(mul(ga, y))); // -g a / b² = -(g / b)(a / b)
    }
    case GradOp::maximum: {
        const Tensor to_a = ge(x, n.inputs[1]->value);
        return both(where(to_a, g, k(0)), where(to_a, k(0), g));
    }
    case GradOp::add_scalar:
        return {g};
    case GradOp::mul_scalar:
        return {mul(g, k(n.f0))};
    case GradOp::pow_scalar:
        return {mul(g, mul(k(n.f0), pow(x, k(n.f0 - 1))))};
    case GradOp::neg:
        return {neg(g)};
    case GradOp::exp:
        return {mul(g, y)};
    case GradOp::log:
        return {div(g, x)};
    case GradOp::sqrt:
        return {div(mul(g, k(0.5)), y)};
    case GradOp::rsqrt:
        return {mul(g, mul(k(-0.5), mul(y, square(y))))};
    case GradOp::square:
        return {mul(g, mul(x, k(2)))};
    case GradOp::abs:
        return {mul(g, sign(x))};
    case GradOp::sin:
        return {mul(g, cos(x))};
    case GradOp::cos:
        return {neg(mul(g, sin(x)))};
    case GradOp::tanh:
        return {mul(g, sub(k(1), square(y)))};
    case GradOp::sigmoid:
        return {mul(g, mul(y, sub(k(1), y)))};
    case GradOp::relu:
        return {where(gt(x, k(0)), g, k(0))};
    case GradOp::leaky_relu:
        return {where(gt(x, k(0)), g, mul(g, k(n.f0)))};
    case GradOp::gelu:
        return {mul(g, gelu_slope(x, n.flag))};
    case GradOp::silu: {
        const Tensor s = sigmoid(x);
        return {mul(g, mul(s, add(k(1), mul(x, sub(k(1), s)))))};
    }
    case GradOp::softplus: {
        const Tensor bx = mul(x, k(n.f0));
        return {where(gt(bx, k(n.f1)), g, mul(g, sigmoid(bx)))};
    }
    case GradOp::clamp: {
        const Tensor inside = logical_and(ge(x, k(n.f0)), le(x, k(n.f1)));
        return {where(inside, g, k(0))};
    }
    default:
        throw std::logic_error("mensurflow: elementwise_grads() got a non-elementwise node");
    }
}

} // namespace mensurflow
