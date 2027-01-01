// BLAS and neural-network ops on Vars, and their gradients. The backward of a BLAS op is BLAS: gemms with
// transpose flags. The backward of conv2d is a conv_transpose2d (the input's gradient) and a conv2d of
// the input with the output's gradient as the filter (the weight's).
#include "autograd/autograd.hpp"

#include "ops/ops.hpp"

#include <mensurflow/blas/gemm.hpp>
#include <mensurflow/blas/level2.hpp>
#include <mensurflow/blas/matmul.hpp>
#include <mensurflow/elementwise.hpp>
#include <mensurflow/indexing.hpp>
#include <mensurflow/movement.hpp>
#include <mensurflow/random.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace mensurflow {

[[noreturn]] static void unsupported(const char* op, const std::string& what) {
    throw std::invalid_argument(std::string("mensurflow: autograd ") + op + ": " + what);
}

// ---- BLAS ----

Var gemm(const Var& a, const Var& b, const Var* c, GemmParams what) {
    const Tensor* cv = c ? &value(*c) : nullptr;
    Var out = record(gemm(value(a), value(b), cv, what), GradOp::gemm, {node_of(&a), node_of(&b), node_of(c)});
    out.node->gemm = what;
    return out;
}

Var matmul(const Var& a, const Var& b) {
    const int ra = rank(value(a)), rb = rank(value(b));
    if (ra == 1) {
        return squeeze(matmul(unsqueeze(a, 0), b), -2);
    }
    if (rb == 1) {
        return squeeze(matmul(a, unsqueeze(b, 1)), -1);
    }
    if (ra == 2 && rb == 2) {
        return record(matmul(value(a), value(b)), GradOp::matmul, {node_of(&a), node_of(&b)});
    }
    if (rb == 2) { // [..., m, k]·[k, n]: one gemm over every row
        Shape shape = value(a).shape;
        shape.back() = value(b).shape[1];
        return reshape(matmul(reshape(a, {-1, value(a).shape.back()}), b), shape);
    }
    if (ra != rb || !std::equal(value(a).shape.begin(), value(a).shape.end() - 2, value(b).shape.begin())) {
        unsupported("matmul", "batched inputs need the same batch axes, not " + to_string(value(a).shape) + " and " +
                                  to_string(value(b).shape));
    }
    Shape shape = value(a).shape;
    shape.back() = value(b).shape.back();
    const Shape& sa = value(a).shape;
    const Shape& sb = value(b).shape;
    Var a3 = reshape(a, {-1, sa[sa.size() - 2], sa.back()});
    Var b3 = reshape(b, {-1, sb[sb.size() - 2], sb.back()});
    Var out = record(gemm_strided_batched(value(a3), value(b3)), GradOp::batched_matmul, {node_of(&a3), node_of(&b3)});
    return reshape(out, shape);
}

Var linear(const Var& x, const Var& weight, const Var* bias) {
    const Tensor& xv = value(x);
    if (rank(xv) == 1) {
        return squeeze(linear(unsqueeze(x, 0), weight, bias), 0);
    }
    if (rank(xv) > 2) {
        Shape shape = xv.shape;
        shape.back() = value(weight).shape[0];
        return reshape(linear(reshape(x, {-1, xv.shape.back()}), weight, bias), shape);
    }
    return gemm(x, weight, bias, {.beta = bias ? 1.0f : 0.0f, .trans_b = true});
}

// y = alpha op(a) op(b) + beta c. With g the gradient of y, op(a)'s is alpha g op(b)ᵀ and op(b)'s is
// alpha op(a)ᵀ g; a stored transposed takes the transpose of those, which is a gemm with swapped inputs.
static std::vector<Tensor> gemm_grads(const Node& n, const Tensor& g) {
    const Tensor& a = n.inputs[0]->value;
    const Tensor& b = n.inputs[1]->value;
    const GemmParams p = n.gemm;
    std::vector<Tensor> grads(3);
    if (n.inputs[0]->requires_grad) {
        grads[0] = p.trans_a ? gemm(b, g, nullptr, {.alpha = p.alpha, .trans_a = p.trans_b, .trans_b = true})
                             : gemm(g, b, nullptr, {.alpha = p.alpha, .trans_b = !p.trans_b});
    }
    if (n.inputs[1]->requires_grad) {
        grads[1] = p.trans_b ? gemm(g, a, nullptr, {.alpha = p.alpha, .trans_a = true, .trans_b = p.trans_a})
                             : gemm(a, g, nullptr, {.alpha = p.alpha, .trans_a = !p.trans_a});
    }
    if (n.inputs[2] && n.inputs[2]->requires_grad && p.beta != 0) {
        const Tensor gc = p.beta == 1 ? g : mul(g, constant_like(g, p.beta));
        grads[2] = sum_to_shape(gc, n.inputs[2]->value.shape);
    }
    return grads;
}

static std::vector<Tensor> matmul_grads(const Node& n, const Tensor& g, bool batched) {
    const Tensor& a = n.inputs[0]->value;
    const Tensor& b = n.inputs[1]->value;
    auto mm = [&](const Tensor& x, const Tensor& y, GemmParams p) {
        return batched ? gemm_strided_batched(x, y, nullptr, p) : gemm(x, y, nullptr, p);
    };
    std::vector<Tensor> grads(2);
    if (n.inputs[0]->requires_grad) {
        grads[0] = mm(g, b, {.trans_b = true});
    }
    if (n.inputs[1]->requires_grad) {
        grads[1] = mm(a, g, {.trans_a = true});
    }
    return grads;
}

// ---- normalization, softmax, dropout, attention ----

Var softmax(const Var& x, int axis) {
    Var out = record(softmax(value(x), axis), GradOp::softmax, {node_of(&x)});
    out.node->ints = {axis};
    return out;
}
Var log_softmax(const Var& x, int axis) {
    Var out = record(log_softmax(value(x), axis), GradOp::log_softmax, {node_of(&x)});
    out.node->ints = {axis};
    return out;
}

Var layer_norm(const Var& x, const Shape& normalized_shape, const Var* weight, const Var* bias, float eps) {
    const Tensor* w = weight ? &value(*weight) : nullptr;
    const Tensor* b = bias ? &value(*bias) : nullptr;
    Var out = record(layer_norm(value(x), normalized_shape, w, b, eps), GradOp::layer_norm,
                     {node_of(&x), node_of(weight), node_of(bias)});
    out.node->ints = normalized_shape;
    out.node->f0 = eps;
    return out;
}
Var rms_norm(const Var& x, const Shape& normalized_shape, const Var* weight, float eps) {
    const Tensor* w = weight ? &value(*weight) : nullptr;
    Var out = record(rms_norm(value(x), normalized_shape, w, eps), GradOp::rms_norm, {node_of(&x), node_of(weight)});
    out.node->ints = normalized_shape;
    out.node->f0 = eps;
    return out;
}

// The last `count` axes of x: the ones a norm normalizes over.
static Axes last_axes(const Tensor& x, size_t count) {
    std::vector<int> axes;
    for (size_t i = 0; i < count; ++i) {
        axes.push_back(int(size_t(rank(x)) - count + i));
    }
    return Axes(axes);
}

// With x̂ the normalized x and ĝ = g·weight: layer_norm's x gradient is rstd (ĝ - mean(ĝ) - x̂ mean(ĝ x̂)),
// rms_norm's the same without the mean(ĝ) term (no mean was subtracted). Means over the normalized axes.
static std::vector<Tensor> norm_grads(const Node& n, const Tensor& g, bool rms) {
    const Tensor& x = n.inputs[0]->value;
    const Axes axes = last_axes(x, n.ints.size());
    const Tensor eps = constant_like(x, n.f0);
    const Tensor centered = rms ? x : sub(x, mean(x, axes, true));
    const Tensor rstd = rsqrt(add(mean(square(centered), axes, true), eps));
    const Tensor xhat = mul(centered, rstd);
    const Node* weight = n.inputs[1].get();
    const Tensor gh = weight ? mul(g, weight->value) : g;
    Tensor inner = sub(gh, mul(xhat, mean(mul(gh, xhat), axes, true)));
    if (!rms) {
        inner = sub(inner, mean(gh, axes, true));
    }
    std::vector<Tensor> grads(n.inputs.size());
    grads[0] = mul(rstd, inner);
    if (weight && weight->requires_grad) {
        grads[1] = sum_to_shape(mul(g, xhat), weight->value.shape);
    }
    if (!rms && n.inputs[2] && n.inputs[2]->requires_grad) {
        grads[2] = sum_to_shape(g, n.inputs[2]->value.shape);
    }
    return grads;
}

Var dropout(const Var& x, float probability, bool training, uint64_t seed) {
    if (!training || probability == 0) {
        return x;
    }
    const DropoutResult r = dropout(value(x), probability, true, seed);
    Var out = record(r.output, GradOp::dropout, {node_of(&x)});
    if (out.node->requires_grad) {
        const double keep = probability >= 1 ? 0.0 : 1.0 / (1.0 - probability);
        out.node->saved = {mul(cast(r.mask, DType::f32), constant_like(r.output, keep))};
    }
    return out;
}

// Made of ops on Vars, so its gradient comes from theirs: the scores, a causal mask of -inf added as a
// constant (its gradient goes nowhere), the softmax and the second product.
Var attention(const Var& q, const Var& k, const Var& v, bool causal, float scale) {
    const Shape& qs = value(q).shape;
    if (qs.size() < 2) {
        unsupported("attention", "q needs at least 2 dimensions, not " + to_string(qs));
    }
    const int64_t l = qs[qs.size() - 2], d = qs.back();
    const int64_t s = value(k).shape[value(k).shape.size() - 2];
    const Var q3 = reshape(q, {-1, l, d});
    const Var k3 = reshape(k, {-1, s, d});
    const Var v3 = reshape(v, {-1, s, value(v).shape.back()});
    Var scores = mul(matmul(q3, transpose(k3, 1, 2)), scale != 0 ? scale : float(1 / std::sqrt(double(d))));
    if (causal) {
        const Tensor hidden = full_on({l, s}, -std::numeric_limits<double>::infinity(), DType::f32, device_of(value(q)));
        scores = add(scores, constant(triu(hidden, s - l + 1)));
    }
    Shape shape = qs;
    shape.back() = value(v).shape.back();
    return reshape(matmul(softmax(scores, -1), v3), shape);
}

std::vector<Tensor> conv_pool_grads(const Node& n, const Tensor& g); // below
std::vector<Tensor> loss_grads(const Node& n, const Tensor& g);      // in losses.cpp

std::vector<Tensor> nn_grads(const Node& n, const Tensor& g) {
    switch (n.op) {
    case GradOp::matmul:
        return matmul_grads(n, g, false);
    case GradOp::batched_matmul:
        return matmul_grads(n, g, true);
    case GradOp::gemm:
        return gemm_grads(n, g);
    case GradOp::softmax: {
        const Tensor& y = n.value;
        return {mul(y, sub(g, sum(mul(g, y), int(n.ints[0]), true)))};
    }
    case GradOp::log_softmax:
        return {sub(g, mul(exp(n.value), sum(g, int(n.ints[0]), true)))};
    case GradOp::layer_norm:
        return norm_grads(n, g, false);
    case GradOp::rms_norm:
        return norm_grads(n, g, true);
    case GradOp::dropout:
        return {mul(g, n.saved[0])};
    case GradOp::conv2d:
    case GradOp::max_pool2d:
    case GradOp::avg_pool2d:
        return conv_pool_grads(n, g);
    default:
        return loss_grads(n, g);
    }
}

} // namespace mensurflow
