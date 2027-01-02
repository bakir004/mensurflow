// Reductions, views and indexing on Vars, and their gradients. The gradient of a reduction is the output's
// gradient broadcast back over the reduced axes; of a view, the reverse view; of a piece taken out of x
// (slice, select, gather, embedding), the piece's gradient written (or added, where indices repeat) into zeros.
#include "autograd/autograd.hpp"

#include <mensurflow/elementwise.hpp>
#include <mensurflow/indexing.hpp>
#include <mensurflow/movement.hpp>
#include <mensurflow/reduction.hpp>
#include <stdexcept>

namespace mensurflow {

static std::vector<int64_t> ints_of(const Axes& axes) { return {axes.list.begin(), axes.list.end()}; }

static Var reduction(const Var& x, Tensor value, GradOp op, const Axes& axes, bool keepdim) {
    Var out = record(std::move(value), op, {node_of(&x)});
    out.node->ints = ints_of(axes);
    out.node->flag = keepdim;
    return out;
}

Var sum(const Var& x, Axes axes, bool keepdim) {
    return reduction(x, sum(value(x), axes, keepdim), GradOp::sum, axes, keepdim);
}
Var mean(const Var& x, Axes axes, bool keepdim) {
    return reduction(x, mean(value(x), axes, keepdim), GradOp::mean, axes, keepdim);
}
Var max(const Var& x, Axes axes, bool keepdim) {
    return reduction(x, max(value(x), axes, keepdim), GradOp::max, axes, keepdim);
}
Var logsumexp(const Var& x, Axes axes, bool keepdim) {
    return reduction(x, logsumexp(value(x), axes, keepdim), GradOp::logsumexp, axes, keepdim);
}

Var reshape(const Var& x, Shape shape) { return record(reshape(value(x), std::move(shape)), GradOp::reshape, {node_of(&x)}); }
Var flatten(const Var& x, int start_axis, int end_axis) { return reshape(x, flatten(value(x), start_axis, end_axis).shape); }
Var unsqueeze(const Var& x, int axis) { return reshape(x, unsqueeze(value(x), axis).shape); }
Var squeeze(const Var& x, int axis) { return reshape(x, squeeze(value(x), axis).shape); }

Var transpose(const Var& x, int dim0, int dim1) {
    Var out = record(transpose(value(x), dim0, dim1), GradOp::transpose, {node_of(&x)});
    out.node->ints = {dim0, dim1};
    return out;
}
Var permute(const Var& x, const std::vector<int>& order) {
    Var out = record(permute(value(x), order), GradOp::permute, {node_of(&x)});
    out.node->ints = {order.begin(), order.end()};
    return out;
}
Var broadcast_to(const Var& x, const Shape& shape) {
    return record(broadcast_to(value(x), shape), GradOp::broadcast_to, {node_of(&x)});
}
Var slice(const Var& x, int axis, int64_t start, int64_t end, int64_t step) {
    Var out = record(slice(value(x), axis, start, end, step), GradOp::slice, {node_of(&x)});
    out.node->ints = {axis, start, end, step};
    return out;
}
Var select(const Var& x, int axis, int64_t index) {
    Var out = record(select(value(x), axis, index), GradOp::select, {node_of(&x)});
    out.node->ints = {axis, index};
    return out;
}

Var concat(const std::vector<Var>& vars, int axis) {
    std::vector<Tensor> values;
    std::vector<std::shared_ptr<Node>> inputs;
    for (const Var& v : vars) {
        values.push_back(value(v));
        inputs.push_back(node_of(&v));
    }
    Var out = record(concat(values, axis), GradOp::concat, std::move(inputs));
    out.node->ints = {axis < 0 ? axis + rank(values[0]) : axis};
    return out;
}
Var stack(const std::vector<Var>& vars, int axis) {
    const int r = vars.empty() ? 0 : rank(value(vars[0]));
    const int at = axis < 0 ? axis + r + 1 : axis;
    std::vector<Var> parts;
    for (const Var& v : vars) {
        parts.push_back(unsqueeze(v, at));
    }
    return concat(parts, at);
}

Var gather(const Var& x, const Tensor& indices, int axis) {
    Var out = record(gather(value(x), indices, axis), GradOp::gather, {node_of(&x)});
    out.node->saved = {indices};
    out.node->ints = {axis};
    return out;
}
Var embedding(const Var& weight, const Tensor& indices) {
    Var out = record(embedding(value(weight), indices), GradOp::embedding, {node_of(&weight)});
    out.node->saved = {indices};
    return out;
}

std::vector<Tensor> shape_grads(const Node& n, const Tensor& g) {
    const Tensor& x = n.inputs[0]->value;
    auto spread = [&](const Tensor& t) { // a reduction's output (or its gradient) over x's shape
        return broadcast_to(n.flag ? t : reshape(t, kept_shape(x.shape, n.ints)), x.shape);
    };
    switch (n.op) {
    case GradOp::sum:
        return {spread(g)};
    case GradOp::mean:
        return {mul(spread(g), constant_like(g, double(numel(n.value)) / double(numel(x))))};
    case GradOp::max: {
        const Tensor hit = cast(eq(x, spread(n.value)), DType::f32);
        const Tensor ties = sum(hit, axes_of(n.ints), true);
        return {mul(hit, broadcast_to(div(n.flag ? g : reshape(g, ties.shape), ties), x.shape))};
    }
    case GradOp::logsumexp:
        return {mul(spread(g), exp(sub(x, spread(n.value))))};
    case GradOp::reshape:
        return {reshape(g, x.shape)};
    case GradOp::transpose:
        return {transpose(g, int(n.ints[0]), int(n.ints[1]))};
    case GradOp::permute: {
        std::vector<int> inverse(n.ints.size());
        for (size_t i = 0; i < n.ints.size(); ++i) {
            inverse[size_t(n.ints[i])] = int(i);
        }
        return {permute(g, inverse)};
    }
    case GradOp::broadcast_to:
        return {sum_to_shape(g, x.shape)};
    case GradOp::slice:
        return {slice_scatter(zeros_like(x), g, int(n.ints[0]), n.ints[1], n.ints[2], n.ints[3])};
    case GradOp::select:
        return {select_scatter(zeros_like(x), g, int(n.ints[0]), n.ints[1])};
    case GradOp::concat: {
        const int axis = int(n.ints[0]);
        std::vector<Tensor> grads;
        int64_t start = 0;
        for (const auto& in : n.inputs) {
            const int64_t size = in->value.shape[size_t(axis)];
            grads.push_back(slice(g, axis, start, start + size));
            start += size;
        }
        return grads;
    }
    case GradOp::gather:
        return {scatter_reduce(zeros_like(x), int(n.ints[0]), n.saved[0], g, ScatterReduction::sum)};
    case GradOp::embedding: {
        const int64_t d = x.shape[1];
        const Tensor rows = reshape(g, {numel(g) / d, d});
        return {index_put(zeros_like(x), {flatten(n.saved[0])}, rows, true)};
    }
    default:
        throw std::logic_error("mensurflow: shape_grads() got a node of another group");
    }
}

} // namespace mensurflow
