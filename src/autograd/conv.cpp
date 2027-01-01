// conv2d and the 2-d pools on Vars, and their gradients, all made of the forward ops:
//
//   conv2d, x's gradient:      conv_transpose2d(g, weight), the same stride, padding and dilation, with the
//                              output padding that gives back x's size
//   conv2d, weight's gradient: dw[o, c, i, j] = Σ g[n, o, y, x] · x[n, c, y s + i d, x s + j d], one gemm:
//                              g as [O, N·Ho·Wo] times the patches of x as [C·kh·kw, N·Ho·Wo]ᵀ (the patches
//                              a strided view of the padded x, packed by one copy)
//   max_pool2d:                the gradient added at the index of each maximum (scatter_reduce)
//   avg_pool2d:                conv_transpose2d of each channel by a kernel of 1 / (kh kw)
#include "autograd/autograd.hpp"

#include "ops/ops.hpp"

#include <mensurflow/blas/gemm.hpp>
#include <mensurflow/conv.hpp>
#include <mensurflow/indexing.hpp>
#include <mensurflow/movement.hpp>
#include <mensurflow/reduction.hpp>

#include <stdexcept>

namespace mensurflow {

Var conv2d(const Var& x, const Var& weight, const Var* bias, Size2d stride, Size2d padding, Size2d dilation) {
    const Tensor* b = bias ? &value(*bias) : nullptr;
    Var out = record(conv2d(value(x), value(weight), b, stride, padding, dilation, 1), GradOp::conv2d,
                     {node_of(&x), node_of(&weight), node_of(bias)});
    out.node->ints = {stride.h, stride.w, padding.h, padding.w, dilation.h, dilation.w};
    return out;
}

static Size2d window_stride(Size2d kernel, Size2d stride) {
    return {stride.h == 0 ? kernel.h : stride.h, stride.w == 0 ? kernel.w : stride.w};
}

Var max_pool2d(const Var& x, Size2d kernel, Size2d stride, Size2d padding) {
    MaxPool2dResult r = max_pool2d_with_indices(value(x), kernel, stride, padding);
    Var out = record(r.output, GradOp::max_pool2d, {node_of(&x)});
    out.node->saved = {r.indices};
    return out;
}

Var avg_pool2d(const Var& x, Size2d kernel, Size2d stride, Size2d padding) {
    stride = window_stride(kernel, stride);
    Var out = record(avg_pool2d(value(x), kernel, stride, padding, true), GradOp::avg_pool2d, {node_of(&x)});
    out.node->ints = {kernel.h, kernel.w, stride.h, stride.w, padding.h, padding.w};
    return out;
}

// The output padding that makes a transposed convolution of an [.., ho, ..] input come out at `size`.
static int64_t output_padding(int64_t size, int64_t out, int64_t k, int64_t s, int64_t p, int64_t d) {
    return size - ((out - 1) * s - 2 * p + d * (k - 1) + 1);
}

static std::vector<Tensor> conv2d_grads(const Node& n, const Tensor& g) {
    const Tensor& x = n.inputs[0]->value;
    const Tensor& w = n.inputs[1]->value;
    const Size2d stride = {n.ints[0], n.ints[1]}, padding = {n.ints[2], n.ints[3]}, dilation = {n.ints[4], n.ints[5]};
    const int64_t kh = w.shape[2], kw = w.shape[3];
    std::vector<Tensor> grads(3);
    if (n.inputs[0]->requires_grad) {
        const Size2d extra = {output_padding(x.shape[2], g.shape[2], kh, stride.h, padding.h, dilation.h),
                              output_padding(x.shape[3], g.shape[3], kw, stride.w, padding.w, dilation.w)};
        grads[0] = conv_transpose2d(g, w, nullptr, stride, padding, extra, dilation);
    }
    if (n.inputs[1]->requires_grad) {
        const int64_t batch = x.shape[0], c = x.shape[1], o = w.shape[0], ho = g.shape[2], wo = g.shape[3];
        const Tensor xp = contiguous(pad(x, {padding.w, padding.w, padding.h, padding.h}));
        const int64_t h = xp.shape[2], wd = xp.shape[3];
        const Tensor patches = as_strided(xp, {c, kh, kw, batch, ho, wo},
                                          {h * wd, dilation.h * wd, dilation.w, c * h * wd, stride.h * wd, stride.w});
        const Tensor cols = reshape(contiguous(patches), {c * kh * kw, batch * ho * wo});
        const Tensor rows = reshape(contiguous(permute(g, {1, 0, 2, 3})), {o, batch * ho * wo});
        grads[1] = reshape(gemm(rows, cols, nullptr, {.trans_b = true}), w.shape);
    }
    if (n.inputs[2] && n.inputs[2]->requires_grad) {
        grads[2] = sum(g, {0, 2, 3});
    }
    return grads;
}

std::vector<Tensor> conv_pool_grads(const Node& n, const Tensor& g) {
    const Tensor& x = n.inputs[0]->value;
    const int64_t batch = x.shape[0], channels = x.shape[1], h = x.shape[2], w = x.shape[3];
    switch (n.op) {
    case GradOp::conv2d:
        return conv2d_grads(n, g);
    case GradOp::max_pool2d: {
        const int64_t cells = g.shape[2] * g.shape[3];
        const Tensor into = zeros_like(reshape(x, {batch, channels, h * w}));
        const Tensor added = scatter_reduce(into, 2, reshape(n.saved[0], {batch, channels, cells}),
                                            reshape(g, {batch, channels, cells}), ScatterReduction::sum);
        return {reshape(added, x.shape)};
    }
    case GradOp::avg_pool2d: {
        const Size2d kernel = {n.ints[0], n.ints[1]}, stride = {n.ints[2], n.ints[3]}, padding = {n.ints[4], n.ints[5]};
        const Tensor each = full_on({1, 1, kernel.h, kernel.w}, 1.0 / double(kernel.h * kernel.w), DType::f32,
                                    device_of(g));
        const Size2d extra = {output_padding(h, g.shape[2], kernel.h, stride.h, padding.h, 1),
                              output_padding(w, g.shape[3], kernel.w, stride.w, padding.w, 1)};
        const Tensor planes = reshape(g, {batch * channels, 1, g.shape[2], g.shape[3]});
        return {reshape(conv_transpose2d(planes, each, nullptr, stride, padding, extra), x.shape)};
    }
    default:
        throw std::logic_error("mensurflow: conv_pool_grads() got a node of another group");
    }
}

} // namespace mensurflow
