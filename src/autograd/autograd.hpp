// Internal part of autograd: the Node a Var points to, and the backward formulas. The public part is
// include/mensurflow/autograd.hpp.
//
// How it works: every op on Vars computes its value with the Tensor op and, if an input needs a gradient,
// records a Node: which op (GradOp), its inputs, and what its backward needs. backward() sorts the nodes
// reachable from the loss so that each comes after every node that uses it, then walks them from the loss:
// each node's gradient is complete by the time it is reached, input_grads() turns it into one gradient
// per input, and those are added into the inputs' grads.
#pragma once

#include <mensurflow/autograd.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace mensurflow {

// The op that made a Node, and what its fields hold (all else unused). "a, b" are inputs[0], inputs[1].
enum class GradOp : uint8_t {
    leaf, // a param or a constant
    // elementwise, broadcasting: a, b
    add,
    sub,
    mul,
    div,
    maximum,
    add_scalar, // a
    mul_scalar, // a; f0 the factor
    pow_scalar, // a; f0 the exponent
    neg,
    exp,
    log,
    sqrt,
    rsqrt,
    square,
    abs,
    sin,
    cos,
    tanh,
    sigmoid,
    relu,
    leaky_relu, // f0 the slope
    gelu,       // flag approximate
    silu,
    softplus, // f0 beta, f1 threshold
    clamp,    // f0 lower, f1 upper
    // reductions: ints the axes (empty: all), flag keepdim
    sum,
    mean,
    max,
    logsumexp,
    // shapes
    reshape,      // (the input's shape is its value's)
    transpose,    // ints {dim0, dim1}
    permute,      // ints the order
    broadcast_to, //
    slice,        // ints {axis, start, end, step}
    select,       // ints {axis, index}
    concat,       // inputs the parts; ints {axis}
    gather,       // saved[0] the indices; ints {axis}
    embedding,    // saved[0] the indices
    // BLAS
    matmul,         // 2-d
    batched_matmul, // 3-d
    gemm,           // a, b, c (c may be null); gemm the params
    // neural networks
    softmax,         // ints {axis}
    log_softmax,     // ints {axis}
    layer_norm,      // x, weight, bias (may be null); ints the normalized shape; f0 eps
    rms_norm,        // x, weight (may be null); ints the normalized shape; f0 eps
    dropout,         // saved[0] the mask times 1 / (1 - p)
    conv2d,          // x, weight, bias (may be null); ints {stride h, w, padding h, w, dilation h, w}
    max_pool2d,      // saved[0] the i64 indices
    avg_pool2d,      // ints {kernel h, w, stride h, w, padding h, w}
    mse_loss,        // input, target; ints {reduction}
    bce_with_logits, // logits, target; ints {reduction}
    cross_entropy,   // saved[0] the labels; ints {reduction}; f0 label smoothing
    nll_loss,        // saved[0] the labels; ints {reduction}
};

struct Node {
    Tensor value;
    Tensor grad;                // added up by backward(); empty until the first gradient arrives
    bool requires_grad = false; // a param, or made from one
    GradOp op = GradOp::leaf;
    std::vector<std::shared_ptr<Node>> inputs; // an optional input not given is null
    std::vector<Tensor> saved;                  // besides the inputs' values, what the backward reads
    std::vector<int64_t> ints;                  // the op's integer arguments (see GradOp)
    float f0 = 0, f1 = 0;
    bool flag = false;
    GemmParams gemm;
};

// The gradient of each of n's inputs (an empty Tensor for one without a gradient), given g, the gradient
// of n's value. Split by group: elementwise.cpp, shapes.cpp, nn.cpp.
std::vector<Tensor> input_grads(const Node& n, const Tensor& g);
std::vector<Tensor> elementwise_grads(const Node& n, const Tensor& g);
std::vector<Tensor> shape_grads(const Node& n, const Tensor& g);
std::vector<Tensor> nn_grads(const Node& n, const Tensor& g);

// The output of an op on Vars: a Node with `value`, recording op and inputs if grad mode is on and an input
// requires a gradient (otherwise a constant). The caller fills in the op's fields on the returned node.
Var record(Tensor value, GradOp op, std::vector<std::shared_ptr<Node>> inputs);
std::shared_ptr<Node> node_of(const Var* v); // v's node, or null for an absent optional input
const Tensor& value_of(const Node& n);

// Helpers for the formulas: constants on g's device (ops take no host tensors), axes as a list.
Tensor constant_like(const Tensor& like, double v); // 0-d f32 on like's device
Axes axes_of(const std::vector<int64_t>& ints);
// The shape of a reduction's output with keepdim: x's shape with the reduced axes (all if none) set to 1.
Shape kept_shape(const Shape& x, const std::vector<int64_t>& axes);

} // namespace mensurflow
