// Reverse-mode automatic differentiation on top of the ops: a Var is a tensor that remembers the op that made
// it, backward(loss) walks those records from the loss back to the params and adds each one's gradient.
// The internal part (Node, GradOp, the backward formulas) is src/autograd/.
//
// Every backward formula is made of ordinary ops (the backward of matmul is two gemms, of relu a where, ...),
// so gradients are computed on the device the forward ran on and never leave it:
//
//   Var w = param(to(xavier_uniform({784, 128}), gpu(0)));
//   Var x = constant(to(images, gpu(0)));
//   Var loss = cross_entropy(relu(matmul(x, w)), constant(labels_on_gpu));
//   backward(loss);                       // grad(w) is on gpu(0)
//   sgd_step({w}, 0.1f);                  // the update too
//
// Gradients add up over backward() calls, as in PyTorch: zero_grad() before each step. backward() frees the
// records it walked (only the values stay), so it runs once per forward pass.
#pragma once

#include <mensurflow/conv.hpp>
#include <mensurflow/nn.hpp>
#include <mensurflow/reduction.hpp>
#include <mensurflow/tensor.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace mensurflow {

struct Node; // one recorded value; defined in src/autograd/autograd.hpp

struct Var {
    std::shared_ptr<Node> node; // null for a default-constructed Var
};

// Leaves
Var param(Tensor value);    // a value to differentiate with respect to: backward() gives it a gradient
Var constant(Tensor value); // data: inputs, targets, masks; no gradient flows into it

// Reading
const Tensor& value(const Var& v);
Tensor& value(Var& v);           // a param's value, for updating it by hand (mf::sgd(value(w), grad(w), lr))
Tensor grad(const Var& v);       // the gradient backward() added up; an empty Tensor (no storage) if none
bool requires_grad(const Var& v); // a param, or made by an op from at least one
Var detach(const Var& v);        // the same value as a constant

// Differentiating. loss must have one element (its gradient is 1); backward(out, seed) starts from any
// output with a gradient of out's shape, on out's device.
void backward(const Var& loss);
void backward(const Var& out, const Tensor& seed);
void zero_grad(const std::vector<Var>& params);

// While a NoGrad is alive on this thread, ops on Vars record nothing (evaluation, inference).
struct NoGrad {
    bool previous;
    NoGrad();
    ~NoGrad();
    NoGrad(const NoGrad&) = delete;
    NoGrad& operator=(const NoGrad&) = delete;
};

// ---- ops on Vars: the same names and arguments as the Tensor ops, differentiable in every input ----

// Elementwise. Binary ops broadcast; the gradient of a broadcast input is summed back to its shape.
Var add(const Var& a, const Var& b);
Var sub(const Var& a, const Var& b);
Var mul(const Var& a, const Var& b);
Var div(const Var& a, const Var& b);
Var maximum(const Var& a, const Var& b); // the gradient goes to a where a >= b, else to b
Var add(const Var& a, float b);
Var mul(const Var& a, float b);
Var pow(const Var& a, float exponent);
Var neg(const Var& x);
Var exp(const Var& x);
Var log(const Var& x);
Var sqrt(const Var& x);
Var rsqrt(const Var& x);
Var square(const Var& x);
Var abs(const Var& x);
Var sin(const Var& x);
Var cos(const Var& x);
Var tanh(const Var& x);
Var sigmoid(const Var& x);
Var relu(const Var& x);
Var leaky_relu(const Var& x, float negative_slope = 0.01f);
Var gelu(const Var& x, bool approximate = false);
Var silu(const Var& x);
Var softplus(const Var& x, float beta = 1.0f, float threshold = 20.0f);
Var clamp(const Var& x, float lower, float upper);

inline Var operator+(const Var& a, const Var& b) { return add(a, b); }
inline Var operator-(const Var& a, const Var& b) { return sub(a, b); }
inline Var operator*(const Var& a, const Var& b) { return mul(a, b); }
inline Var operator/(const Var& a, const Var& b) { return div(a, b); }
inline Var operator-(const Var& x) { return neg(x); }
inline Var operator+(const Var& a, float b) { return add(a, b); }
inline Var operator-(const Var& a, float b) { return add(a, -b); }
inline Var operator*(const Var& a, float b) { return mul(a, b); }
inline Var operator*(float a, const Var& b) { return mul(b, a); }
inline Var operator/(const Var& a, float b) { return mul(a, 1.0f / b); }

// Reductions
Var sum(const Var& x, Axes axes = {}, bool keepdim = false);
Var mean(const Var& x, Axes axes = {}, bool keepdim = false);
Var max(const Var& x, Axes axes = {}, bool keepdim = false); // ties share the gradient equally
Var logsumexp(const Var& x, Axes axes = {}, bool keepdim = false);

// Shapes (views forward; the backward of each is the reverse view or a scatter into zeros)
Var reshape(const Var& x, Shape shape);
Var flatten(const Var& x, int start_axis = 0, int end_axis = -1);
Var unsqueeze(const Var& x, int axis);
Var squeeze(const Var& x, int axis);
Var transpose(const Var& x, int dim0, int dim1);
Var permute(const Var& x, const std::vector<int>& order);
Var broadcast_to(const Var& x, const Shape& shape);
Var slice(const Var& x, int axis, int64_t start, int64_t end, int64_t step = 1);
Var select(const Var& x, int axis, int64_t index);
Var concat(const std::vector<Var>& vars, int axis = 0);
Var stack(const std::vector<Var>& vars, int axis = 0);
Var gather(const Var& x, const Tensor& indices, int axis = 0);
Var embedding(const Var& weight, const Tensor& indices); // weight [V, D], indices [...] -> [..., D]

// BLAS
Var matmul(const Var& a, const Var& b); // [m, k]·[k, n], [batch, m, k]·[batch, k, n]; a 1-d side as in torch
Var gemm(const Var& a, const Var& b, const Var* c = nullptr, GemmParams what = {}); // a, b 2-d
// x [..., in]·weightᵀ + bias with weight [out, in] and bias [out], as torch.nn.functional.linear.
Var linear(const Var& x, const Var& weight, const Var* bias = nullptr);

// Neural networks
Var softmax(const Var& x, int axis = -1);
Var log_softmax(const Var& x, int axis = -1);
Var layer_norm(const Var& x, const Shape& normalized_shape, const Var* weight = nullptr, const Var* bias = nullptr,
               float eps = 1e-5f);
Var rms_norm(const Var& x, const Shape& normalized_shape, const Var* weight = nullptr, float eps = 1e-5f);
Var dropout(const Var& x, float probability = 0.5f, bool training = true, uint64_t seed = 0);
// q, k, v [..., L, D] (k, v [..., S, D]): softmax(q·kᵀ·scale + mask)·v; scale 0 means 1/sqrt(D). causal
// hides the keys after each query.
Var attention(const Var& q, const Var& k, const Var& v, bool causal = false, float scale = 0);
Var conv2d(const Var& x, const Var& weight, const Var* bias = nullptr, Size2d stride = {1, 1}, Size2d padding = {0, 0},
           Size2d dilation = {1, 1}); // groups = 1
Var max_pool2d(const Var& x, Size2d kernel, Size2d stride = {0, 0}, Size2d padding = {0, 0});
Var avg_pool2d(const Var& x, Size2d kernel, Size2d stride = {0, 0}, Size2d padding = {0, 0}); // padding counted

// Losses: gradients flow into the prediction, and into a target that is a Var too.
Var mse_loss(const Var& input, const Var& target, Reduction reduction = Reduction::mean);
Var bce_with_logits(const Var& logits, const Var& target, Reduction reduction = Reduction::mean);
Var cross_entropy(const Var& logits, const Tensor& labels, Reduction reduction = Reduction::mean,
                  float label_smoothing = 0); // logits [N, C], labels [N]
Var nll_loss(const Var& log_probs, const Tensor& labels, Reduction reduction = Reduction::mean);

// ---- optimizer steps over params, on their device (the Tensor versions in optim.hpp underneath) ----
void sgd_step(const std::vector<Var>& params, float lr, float weight_decay = 0);

struct Adam {
    float lr = 1e-3f, beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, weight_decay = 0;
    bool decoupled = false;           // AdamW
    int64_t step = 0;                 // counted by adam_step
    std::vector<Tensor> first, second; // the moments, one per param, made by the first step
};
void adam_step(const std::vector<Var>& params, Adam& state);

} // namespace mensurflow
