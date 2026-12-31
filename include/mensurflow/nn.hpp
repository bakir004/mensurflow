// Normalization layers and losses. The controllers are src/ops/nn/. All f32.
//
// The normalizations and the losses of two tensors (mse, huber, smooth_l1, bce_with_logits, kl_div) are
// built from reductions and elementwise ops, so they run on every device. The losses that pick by integer
// labels (cross_entropy, nll_loss, accuracy) gather by them, also on every device; a label out of [0, C) is
// an error at the call on the CPU, and when values next come back to the host on a GPU.
#pragma once

#include <mensurflow/device.hpp>
#include <mensurflow/kernel.hpp>
#include <mensurflow/tensor.hpp>

namespace mensurflow {

// ---- normalization: (x - mean) / sqrt(var + eps) * weight + bias, with the biased variance ----

// Over the last normalized_shape.size() axes, which must equal normalized_shape; weight and bias (optional)
// have that shape.
Tensor layer_norm(const Tensor& x, const Shape& normalized_shape, const Tensor* weight = nullptr,
                  const Tensor* bias = nullptr, float eps = 1e-5f, Kernel how = {});
// x / sqrt(mean(x^2) + eps) * weight over the last axes (no mean is subtracted).
Tensor rms_norm(const Tensor& x, const Shape& normalized_shape, const Tensor* weight = nullptr, float eps = 1e-5f,
                Kernel how = {});
// Per channel (axis 1) of an [N, C, ...] x, over the batch and every other axis. In training the batch's
// statistics normalize x and move the running ones: running = (1 - momentum) * running + momentum * batch
// (the variance unbiased there, as in PyTorch); running_mean and running_var are replaced by new tensors.
// Otherwise the running statistics normalize x. weight and bias have shape [C].
Tensor batch_norm(const Tensor& x, Tensor& running_mean, Tensor& running_var, const Tensor* weight = nullptr,
                  const Tensor* bias = nullptr, bool training = true, float momentum = 0.1f, float eps = 1e-5f,
                  Kernel how = {});
// The C channels in `groups` groups, each normalized over its channels and the spatial axes per sample.
Tensor group_norm(const Tensor& x, int64_t groups, const Tensor* weight = nullptr, const Tensor* bias = nullptr,
                  float eps = 1e-5f, Kernel how = {});
// Each (sample, channel) over its spatial axes: group_norm with a group per channel.
Tensor instance_norm(const Tensor& x, const Tensor* weight = nullptr, const Tensor* bias = nullptr, float eps = 1e-5f,
                     Kernel how = {});

// ---- losses ----

enum class Reduction { none, sum, mean };

Tensor mse_loss(const Tensor& input, const Tensor& target, Reduction reduction = Reduction::mean, Kernel how = {});
// 0.5 d^2 for |d| < delta, else delta (|d| - 0.5 delta); d = input - target.
Tensor huber_loss(const Tensor& input, const Tensor& target, Reduction reduction = Reduction::mean, float delta = 1,
                  Kernel how = {});
// 0.5 d^2 / beta for |d| < beta, else |d| - 0.5 beta.
Tensor smooth_l1_loss(const Tensor& input, const Tensor& target, Reduction reduction = Reduction::mean, float beta = 1,
                      Kernel how = {});
// The binary cross-entropy of sigmoid(logits) against targets in [0, 1], computed from the logits.
Tensor bce_with_logits(const Tensor& logits, const Tensor& target, Reduction reduction = Reduction::mean,
                       Kernel how = {});
// KL(target || input) with input as log-probabilities and target as probabilities (or log-probabilities
// when log_target). Reduction::mean divides by the number of elements, as PyTorch does.
Tensor kl_div(const Tensor& input, const Tensor& target, Reduction reduction = Reduction::mean, bool log_target = false,
              Kernel how = {});

// logits [N, C] against labels [N] (i32 or i64, in [0, C)); label_smoothing spreads that much of each
// target uniformly over the C classes.
Tensor cross_entropy(const Tensor& logits, const Tensor& labels, Reduction reduction = Reduction::mean,
                     float label_smoothing = 0, Kernel how = {});
// -log_probs[i, labels[i]].
Tensor nll_loss(const Tensor& log_probs, const Tensor& labels, Reduction reduction = Reduction::mean, Kernel how = {});
// The fraction of rows whose largest logit is at the label, as a 0-d f32.
Tensor accuracy(const Tensor& logits, const Tensor& labels, Kernel how = {});

// ---- recurrent cells (torch.nn.RNNCell, LSTMCell, GRUCell): gemms and elementwise ops, every device ----
// x [B, I], h and c [B, H]; weight_ih [G H, I], weight_hh [G H, H], biases [G H] with G = 1, 4 (i, f, g, o)
// or 3 (r, z, n).
Tensor rnn_cell(const Tensor& x, const Tensor& h, const Tensor& weight_ih, const Tensor& weight_hh,
                const Tensor* bias_ih = nullptr, const Tensor* bias_hh = nullptr, bool relu = false, Kernel how = {});
struct LstmState {
    Tensor h, c;
};
LstmState lstm_cell(const Tensor& x, const Tensor& h, const Tensor& c, const Tensor& weight_ih, const Tensor& weight_hh,
                    const Tensor* bias_ih = nullptr, const Tensor* bias_hh = nullptr, Kernel how = {});
Tensor gru_cell(const Tensor& x, const Tensor& h, const Tensor& weight_ih, const Tensor& weight_hh,
                const Tensor* bias_ih = nullptr, const Tensor* bias_hh = nullptr, Kernel how = {});

// ---- attention ----
// softmax(q kᵀ · scale + mask) v for q [..., L, D], k [..., S, D], v [..., S, Dv] with the same leading axes;
// scale 0 means 1 / sqrt(D). mask (optional) broadcasts to [..., L, S]: f32 is added to the scores (0 or
// -inf), bool keeps the true positions. causal hides keys after each query (j > i + S - L). Rows with nothing to attend to give NaN, as in PyTorch.
Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor* mask = nullptr, bool causal = false,
                 float scale = 0, Kernel how = {});

} // namespace mensurflow
