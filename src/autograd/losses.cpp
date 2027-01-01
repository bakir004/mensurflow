// Losses on Vars and their gradients. Each is one closed-form expression per element, scaled by the loss's
// gradient: divided by the element (or row) count for Reduction::mean, elementwise for Reduction::none.
//
//   mse_loss          2 (input - target)
//   bce_with_logits   sigmoid(logits) - target              (target: -logits)
//   cross_entropy     softmax(logits) - the target distribution (one_hot, smoothed)
//   nll_loss          -one_hot(labels)
#include "autograd/autograd.hpp"

#include <mensurflow/elementwise.hpp>
#include <mensurflow/indexing.hpp>
#include <mensurflow/movement.hpp>
#include <mensurflow/reduction.hpp>

#include <stdexcept>

namespace mensurflow {

static Var loss(Tensor value, GradOp op, const Var& a, const Var* b, Reduction reduction) {
    Var out = record(std::move(value), op, {node_of(&a), node_of(b)});
    out.node->ints = {int64_t(reduction)};
    return out;
}

Var mse_loss(const Var& input, const Var& target, Reduction reduction) {
    return loss(mse_loss(value(input), value(target), reduction), GradOp::mse_loss, input, &target, reduction);
}
Var bce_with_logits(const Var& logits, const Var& target, Reduction reduction) {
    return loss(bce_with_logits(value(logits), value(target), reduction), GradOp::bce_with_logits, logits, &target,
                reduction);
}
Var cross_entropy(const Var& logits, const Tensor& labels, Reduction reduction, float label_smoothing) {
    Var out = loss(cross_entropy(value(logits), labels, reduction, label_smoothing), GradOp::cross_entropy, logits,
                   nullptr, reduction);
    out.node->saved = {labels};
    out.node->f0 = label_smoothing;
    return out;
}
Var nll_loss(const Var& log_probs, const Tensor& labels, Reduction reduction) {
    Var out = loss(nll_loss(value(log_probs), labels, reduction), GradOp::nll_loss, log_probs, nullptr, reduction);
    out.node->saved = {labels};
    return out;
}

// g spread over the per-element (or per-row, rows > 0) terms the loss reduced: g / count for mean, g for
// sum (both 0-d, so they broadcast), g itself, as a column for rows, for none.
static Tensor spread(const Node& n, const Tensor& g, int64_t count, bool rows) {
    switch (Reduction(n.ints[0])) {
    case Reduction::mean:
        return mul(g, constant_like(g, 1.0 / double(count)));
    case Reduction::sum:
        return g;
    case Reduction::none:
        return rows ? unsqueeze(g, 1) : g;
    }
    return g;
}

// A [N, C] f32 of the labels' one-hot rows on the labels' device.
static Tensor one_hot_rows(const Tensor& labels, int64_t classes) { return cast(one_hot(labels, classes), DType::f32); }

std::vector<Tensor> loss_grads(const Node& n, const Tensor& g) {
    const Tensor& x = n.inputs[0]->value;
    auto k = [&](double v) { return constant_like(g, v); };
    switch (n.op) {
    case GradOp::mse_loss:
    case GradOp::bce_with_logits: {
        const Tensor& t = n.inputs[1]->value;
        const Tensor scale = spread(n, g, numel(broadcast_shapes(x.shape, t.shape)), false);
        const bool mse = n.op == GradOp::mse_loss;
        const Tensor gx = mul(scale, mse ? mul(sub(x, t), k(2)) : sub(sigmoid(x), t));
        const Tensor gt = mse ? neg(gx) : mul(scale, neg(x));
        return {sum_to_shape(gx, x.shape), sum_to_shape(gt, t.shape)};
    }
    case GradOp::cross_entropy:
    case GradOp::nll_loss: {
        const int64_t rows = x.shape[0], classes = x.shape[1];
        const Tensor scale = spread(n, g, rows, true);
        Tensor target = one_hot_rows(n.saved[0], classes);
        if (n.op == GradOp::nll_loss) {
            return {mul(scale, neg(target)), {}};
        }
        if (n.f0 != 0) {
            target = add(mul(target, k(1 - n.f0)), k(n.f0 / double(classes)));
        }
        return {mul(scale, sub(softmax(x, 1), target)), {}};
    }
    default:
        throw std::logic_error("mensurflow: autograd has no gradient for this node's op");
    }
}

} // namespace mensurflow
