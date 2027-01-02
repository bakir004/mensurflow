// Normalization and losses, built from reductions and elementwise ops (see include/mensurflow/nn.hpp).
#include <mensurflow/blas/gemm.hpp>
#include <mensurflow/blas/level2.hpp>
#include <mensurflow/elementwise.hpp>
#include <mensurflow/movement.hpp>
#include <mensurflow/indexing.hpp>
#include <mensurflow/nn.hpp>
#include <mensurflow/reduction.hpp>

#include "ops/elementwise/elementwise.hpp"
#include "backends/gpu.hpp"
#include "ops/ops.hpp"
#include "ops/tuned.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <utility>

namespace mensurflow {

// ---- normalization ----

// (x - mean) / sqrt(biased var + eps) over axes.
static Tensor standardize(const Tensor& x, const Axes& axes, float eps, const Kernel& how) {
    const Tensor centered = sub(x, mean(x, axes, true, how), how);
    const Tensor variance = mean(square(centered, how), axes, true, how);
    return mul(centered, rsqrt(unary(UnaryOp::affine, variance, how, 1, eps), how), how);
}

// The Kernel to normalize x with the rows kernel: on a GPU, x contiguous; else none.
static std::optional<Kernel> rows_on_gpu(const char* op, const Tensor& x, const Tensor* weight, const Tensor* bias,
                                         const Kernel& how) {
    Kernel k = how;
    k.device = op_device(op, how.device, {{"x", &x}, {"weight", weight}, {"bias", bias}});
    if (k.device.kind == DeviceKind::cpu || !is_contiguous(x)) {
        return std::nullopt;
    }
    return k;
}

// The rows kernel over rows of n with contiguous copies of weight and bias.
static Tensor normalized_rows(RowsOp op, const Tensor& x, int64_t n, const Tensor* weight, const Tensor* bias,
                              RowsWeights layout, float eps, const Kernel& k) {
    const Tensor w = weight ? contiguous(*weight, k) : Tensor{}, b = bias ? contiguous(*bias, k) : Tensor{};
    layout.weight = weight ? &w : nullptr;
    layout.bias = bias ? &b : nullptr;
    return gpu_rows(op, x, n, layout, eps, k);
}

// t * weight + bias, either optional; `shaped` reshapes each to broadcast against t.
static Tensor scale_shift(Tensor t, const Tensor* weight, const Tensor* bias, const Shape& shaped, const Kernel& how) {
    if (weight) {
        t = mul(t, reshape(*weight, shaped), how);
    }
    if (bias) {
        t = add(t, reshape(*bias, shaped), how);
    }
    return t;
}

static void require_parameter(const char* op, const char* name, const Tensor* t, const Shape& shape) {
    if (t) {
        require_dtype(op, name, *t, {DType::f32});
        require_shape(op, name, *t, shape);
    }
}

// The last normalized_shape.size() axes of x, checked against normalized_shape.
static Axes trailing_axes(const char* op, const Tensor& x, const Shape& normalized_shape) {
    require_dtype(op, "x", x, {DType::f32});
    const int k = int(normalized_shape.size()), r = rank(x);
    if (k == 0 || k > r || !std::equal(normalized_shape.begin(), normalized_shape.end(), x.shape.end() - k)) {
        op_error(op, "normalized_shape " + shape_text(normalized_shape) + " must be the last axes of x " +
                         shape_text(x.shape));
    }
    std::vector<int> axes;
    for (int d = r - k; d < r; ++d) {
        axes.push_back(d);
    }
    return axes;
}

static void require_eps(const char* op, float eps) {
    if (!(eps >= 0)) {
        op_error(op, "eps must not be negative");
    }
}

Tensor layer_norm(const Tensor& x, const Shape& normalized_shape, const Tensor* weight, const Tensor* bias, float eps,
                  Kernel how) {
    const TunedScope tuned("layer_norm", gpu_use, how, {x, optional_input(weight), optional_input(bias)}, {{"dims", int64_t(normalized_shape.size()), false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { layer_norm(in[0], normalized_shape, optional_arg(in[1]), optional_arg(in[2]), eps, k); });
    how = tuned.how;
    const Axes axes = trailing_axes("layer_norm", x, normalized_shape);
    require_parameter("layer_norm", "weight", weight, normalized_shape);
    require_parameter("layer_norm", "bias", bias, normalized_shape);
    require_eps("layer_norm", eps);
    if (const std::optional<Kernel> k = rows_on_gpu("layer_norm", x, weight, bias, how)) {
        return normalized_rows(RowsOp::layer_norm, x, numel(normalized_shape), weight, bias, {}, eps, *k);
    }
    return scale_shift(standardize(x, axes, eps, how), weight, bias, normalized_shape, how);
}

Tensor rms_norm(const Tensor& x, const Shape& normalized_shape, const Tensor* weight, float eps, Kernel how) {
    const TunedScope tuned("rms_norm", gpu_use, how, {x, optional_input(weight)}, {{"dims", int64_t(normalized_shape.size()), false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { rms_norm(in[0], normalized_shape, optional_arg(in[1]), eps, k); });
    how = tuned.how;
    const Axes axes = trailing_axes("rms_norm", x, normalized_shape);
    require_parameter("rms_norm", "weight", weight, normalized_shape);
    require_eps("rms_norm", eps);
    if (const std::optional<Kernel> k = rows_on_gpu("rms_norm", x, weight, nullptr, how)) {
        return normalized_rows(RowsOp::rms_norm, x, numel(normalized_shape), weight, nullptr, {}, eps, *k);
    }
    const Tensor mean_square = mean(square(x, how), axes, true, how);
    const Tensor y = mul(x, rsqrt(unary(UnaryOp::affine, mean_square, how, 1, eps), how), how);
    return scale_shift(y, weight, nullptr, normalized_shape, how);
}

// [C] as [1, C, 1, ...] against a tensor of rank r.
static Shape channel_shape(int64_t channels, int r) {
    Shape shape(size_t(r), 1);
    shape[1] = channels;
    return shape;
}

Tensor batch_norm(const Tensor& x, Tensor& running_mean, Tensor& running_var, const Tensor* weight, const Tensor* bias,
                  bool training, float momentum, float eps, Kernel how) {
    const TunedScope tuned("batch_norm", gpu_use, how, {x, running_mean, running_var, optional_input(weight), optional_input(bias)}, {{"training", training, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { Tensor rm = in[1], rv = in[2]; batch_norm(in[0], rm, rv, optional_arg(in[3]), optional_arg(in[4]), training, momentum, eps, k); });
    how = tuned.how;
    require_dtype("batch_norm", "x", x, {DType::f32});
    require_rank_at_least("batch_norm", "x", x, 2);
    const int64_t channels = x.shape[1];
    require_parameter("batch_norm", "running_mean", &running_mean, {channels});
    require_parameter("batch_norm", "running_var", &running_var, {channels});
    require_parameter("batch_norm", "weight", weight, {channels});
    require_parameter("batch_norm", "bias", bias, {channels});
    require_eps("batch_norm", eps);
    const Shape per_channel = channel_shape(channels, rank(x));
    std::vector<int> axes = {0};
    for (int d = 2; d < rank(x); ++d) {
        axes.push_back(d);
    }
    Tensor y;
    if (training) {
        const int64_t n = numel(x) / std::max<int64_t>(channels, 1);
        if (n < 2) {
            op_error("batch_norm", "training needs more than one value per channel, got " + std::to_string(n));
        }
        const Tensor batch_mean = mean(x, axes, true, how);
        const Tensor centered = sub(x, batch_mean, how);
        const Tensor batch_var = mean(square(centered, how), axes, true, how);
        y = mul(centered, rsqrt(unary(UnaryOp::affine, batch_var, how, 1, eps), how), how);
        running_mean = binary(BinaryOp::axpby, running_mean, reshape(batch_mean, {channels}), how, 1 - momentum, momentum);
        running_var = binary(BinaryOp::axpby, running_var, reshape(batch_var, {channels}), how, 1 - momentum,
                             float(momentum * double(n) / double(n - 1))); // the unbiased variance
    } else {
        const Tensor inv_std = rsqrt(unary(UnaryOp::affine, reshape(running_var, per_channel), how, 1, eps), how);
        y = mul(sub(x, reshape(running_mean, per_channel), how), inv_std, how);
    }
    return scale_shift(y, weight, bias, per_channel, how);
}

Tensor group_norm(const Tensor& x, int64_t groups, const Tensor* weight, const Tensor* bias, float eps, Kernel how) {
    const TunedScope tuned("group_norm", gpu_use, how, {x, optional_input(weight), optional_input(bias)}, {{"groups", groups, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { group_norm(in[0], groups, optional_arg(in[1]), optional_arg(in[2]), eps, k); });
    how = tuned.how;
    require_dtype("group_norm", "x", x, {DType::f32});
    require_rank_at_least("group_norm", "x", x, 2);
    const int64_t channels = x.shape[1];
    if (groups < 1 || channels % groups != 0) {
        op_error("group_norm", std::to_string(channels) + " channels do not split into " + std::to_string(groups) + " groups");
    }
    require_parameter("group_norm", "weight", weight, {channels});
    require_parameter("group_norm", "bias", bias, {channels});
    require_eps("group_norm", eps);
    if (const std::optional<Kernel> k = rows_on_gpu("group_norm", x, weight, bias, how)) {
        const int64_t spatial = channels == 0 ? 0 : numel(x) / (x.shape[0] * channels);
        const RowsWeights layout = {.groups = groups, .per = channels / groups, .inner = std::max<int64_t>(spatial, 1)};
        return normalized_rows(RowsOp::layer_norm, x, channels / groups * spatial, weight, bias, layout, eps, *k);
    }
    const Tensor grouped = reshape(x, {x.shape[0], groups, -1});
    const Tensor y = reshape(standardize(grouped, 2, eps, how), x.shape);
    return scale_shift(y, weight, bias, channel_shape(channels, rank(x)), how);
}

Tensor instance_norm(const Tensor& x, const Tensor* weight, const Tensor* bias, float eps, Kernel how) {
    const TunedScope tuned("instance_norm", gpu_use, how, {x, optional_input(weight), optional_input(bias)}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { instance_norm(in[0], optional_arg(in[1]), optional_arg(in[2]), eps, k); });
    how = tuned.how;
    require_rank_at_least("instance_norm", "x", x, 3);
    return group_norm(x, x.shape[1], weight, bias, eps, how);
}

// ---- losses ----

static Tensor reduced(const Tensor& loss, Reduction reduction, const Kernel& how) {
    switch (reduction) {
    case Reduction::sum:
        return sum(loss, {}, false, how);
    case Reduction::mean:
        return mean(loss, {}, false, how);
    case Reduction::none:
        break;
    }
    return loss;
}

static void require_pair(const char* op, const Tensor& input, const Tensor& target) {
    require_dtype(op, "input", input, {DType::f32});
    require_dtype(op, "target", target, {DType::f32});
    if (input.shape != target.shape) {
        op_error(op, "input " + shape_text(input.shape) + " and target " + shape_text(target.shape) + " differ in shape");
    }
}

Tensor mse_loss(const Tensor& input, const Tensor& target, Reduction reduction, Kernel how) {
    const TunedScope tuned("mse_loss", gpu_use, how, {input, target}, {{"reduction", int64_t(reduction), false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { mse_loss(in[0], in[1], reduction, k); });
    how = tuned.how;
    require_pair("mse_loss", input, target);
    return reduced(square(sub(input, target, how), how), reduction, how);
}

Tensor huber_loss(const Tensor& input, const Tensor& target, Reduction reduction, float delta, Kernel how) {
    const TunedScope tuned("huber_loss", gpu_use, how, {input, target}, {{"reduction", int64_t(reduction), false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { huber_loss(in[0], in[1], reduction, delta, k); });
    how = tuned.how;
    require_pair("huber_loss", input, target);
    if (!(delta > 0)) {
        op_error("huber_loss", "delta must be positive");
    }
    return reduced(unary(UnaryOp::huber, sub(input, target, how), how, delta), reduction, how);
}

Tensor smooth_l1_loss(const Tensor& input, const Tensor& target, Reduction reduction, float beta, Kernel how) {
    const TunedScope tuned("smooth_l1_loss", gpu_use, how, {input, target}, {{"reduction", int64_t(reduction), false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { smooth_l1_loss(in[0], in[1], reduction, beta, k); });
    how = tuned.how;
    require_pair("smooth_l1_loss", input, target);
    if (!(beta > 0)) {
        op_error("smooth_l1_loss", "beta must be positive (beta 0 is the L1 loss: abs(input - target))");
    }
    return reduced(unary(UnaryOp::smooth_l1, sub(input, target, how), how, beta), reduction, how);
}

Tensor bce_with_logits(const Tensor& logits, const Tensor& target, Reduction reduction, Kernel how) {
    const TunedScope tuned("bce_with_logits", gpu_use, how, {logits, target}, {{"reduction", int64_t(reduction), false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { bce_with_logits(in[0], in[1], reduction, k); });
    how = tuned.how;
    require_pair("bce_with_logits", logits, target);
    return reduced(binary(BinaryOp::bce_logits, logits, target, how), reduction, how);
}

Tensor kl_div(const Tensor& input, const Tensor& target, Reduction reduction, bool log_target, Kernel how) {
    const TunedScope tuned("kl_div", gpu_use, how, {input, target}, {{"reduction", int64_t(reduction), false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { kl_div(in[0], in[1], reduction, log_target, k); });
    how = tuned.how;
    require_pair("kl_div", input, target);
    return reduced(binary(log_target ? BinaryOp::kl_div_log : BinaryOp::kl_div, input, target, how), reduction, how);
}

// labels [N] of classes in [0, C) for logits or log-probabilities [N, C]. On the host they are read and
// checked here; on a GPU the gather in picked() checks them (an index error when values next come back).
static void require_labels(const char* op, const Tensor& scores, const Tensor& labels, const Kernel& how) {
    require_dtype(op, "logits", scores, {DType::f32});
    require_dtype(op, "labels", labels, {DType::i32, DType::i64});
    if (rank(scores) != 2 || rank(labels) != 1 || labels.shape[0] != scores.shape[0]) {
        op_error(op, "takes scores [N, C] and labels [N], got " + shape_text(scores.shape) + " and " +
                         shape_text(labels.shape));
    }
    if (op_device(op, how.device, {{"logits", &scores}, {"labels", &labels}}).kind != DeviceKind::cpu) {
        return;
    }
    for (int64_t label : to_ints(labels)) {
        if (label < 0 || label >= scores.shape[1]) {
            op_error(op, "label " + std::to_string(label) + " is not a class in [0, " + std::to_string(scores.shape[1]) + ")");
        }
    }
}

// scores[i, labels[i]] as [N]. On a GPU a gather that refuses labels out of [0, C) (no wrapping from the end).
static Tensor picked(const char* op, const Tensor& scores, const Tensor& labels, const Kernel& how) {
    Kernel k = how;
    k.device = op_device(op, how.device, {{"logits", &scores}, {"labels", &labels}});
    const Tensor column = unsqueeze(labels, 1);
    if (k.device.kind == DeviceKind::cpu) {
        return reshape(gather(scores, column, 1, k), {scores.shape[0]});
    }
    Tensor out = output_on(column.shape, scores.dtype, k.device);
    gpu_gather(out, scores, column, along_axis(op, scores, 1, column, false), k);
    return reshape(out, {scores.shape[0]});
}

Tensor nll_loss(const Tensor& log_probs, const Tensor& labels, Reduction reduction, Kernel how) {
    const TunedScope tuned("nll_loss", gpu_use, how, {log_probs, labels}, {{"reduction", int64_t(reduction), false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { nll_loss(in[0], in[1], reduction, k); });
    how = tuned.how;
    require_labels("nll_loss", log_probs, labels, how);
    return reduced(neg(picked("nll_loss", log_probs, labels, how), how), reduction, how);
}

Tensor cross_entropy(const Tensor& logits, const Tensor& labels, Reduction reduction, float label_smoothing, Kernel how) {
    const TunedScope tuned("cross_entropy", gpu_use, how, {logits, labels}, {{"reduction", int64_t(reduction), false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { cross_entropy(in[0], in[1], reduction, label_smoothing, k); });
    how = tuned.how;
    require_labels("cross_entropy", logits, labels, how);
    if (!(label_smoothing >= 0 && label_smoothing <= 1)) {
        op_error("cross_entropy", "label_smoothing must be in [0, 1]");
    }
    const Tensor log_probs = log_softmax(logits, 1, how);
    Tensor loss = neg(picked("cross_entropy", log_probs, labels, how), how);
    if (label_smoothing > 0) { // (1 - e) * nll + e * (the mean of -log p over the classes)
        loss = binary(BinaryOp::axpby, loss, neg(mean(log_probs, 1, false, how), how), how, 1 - label_smoothing,
                      label_smoothing);
    }
    return reduced(loss, reduction, how);
}

Tensor accuracy(const Tensor& logits, const Tensor& labels, Kernel how) {
    const TunedScope tuned("accuracy", gpu_use, how, {logits, labels}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { accuracy(in[0], in[1], k); });
    how = tuned.how;
    require_labels("accuracy", logits, labels, how);
    if (device_of(logits).kind != DeviceKind::cpu) {
        picked("accuracy", logits, labels, how); // only its range check of the labels
    }
    const Tensor hits = eq(argmax(logits, 1, false, how), cast(labels, DType::i64, how), how);
    return mean(cast(hits, DType::f32, how), {}, false, how);
}

} // namespace mensurflow

// ---- recurrent cells and attention ----

namespace mensurflow {

// x Wᵀ + b, the input or hidden projection of a cell.
static Tensor projection(const char* op, const Tensor& x, const Tensor& weight, const Tensor* bias, int64_t rows,
                         const Kernel& how) {
    require_dtype(op, "weight", weight, {DType::f32});
    if (rank(weight) != 2 || weight.shape[0] != rows || rank(x) != 2 || weight.shape[1] != x.shape[1]) {
        op_error(op, "weight " + shape_text(weight.shape) + " must be [" + std::to_string(rows) + ", " +
                         (rank(x) == 2 ? std::to_string(x.shape[1]) : "?") + "] for input " + shape_text(x.shape));
    }
    if (bias) {
        require_shape(op, "bias", *bias, {rows});
    }
    GemmKernel g;
    g.device = how.device;
    return gemm(x, weight, bias, {.beta = bias ? 1.0f : 0.0f, .trans_b = true}, g);
}

// Both projections of a cell with `gates` gates: [B, gates H] each.
static void cell_projections(const char* op, const Tensor& x, const Tensor& h, const Tensor& weight_ih, const Tensor& weight_hh,
                             const Tensor* bias_ih, const Tensor* bias_hh, int64_t gates, Tensor& from_x, Tensor& from_h,
                             const Kernel& how) {
    require_dtype(op, "x", x, {DType::f32});
    require_dtype(op, "h", h, {DType::f32});
    if (rank(h) != 2 || rank(x) != 2 || h.shape[0] != x.shape[0]) {
        op_error(op, "takes x [B, I] and h [B, H], got " + shape_text(x.shape) + " and " + shape_text(h.shape));
    }
    from_x = projection(op, x, weight_ih, bias_ih, gates * h.shape[1], how);
    from_h = projection(op, h, weight_hh, bias_hh, gates * h.shape[1], how);
}

Tensor rnn_cell(const Tensor& x, const Tensor& h, const Tensor& weight_ih, const Tensor& weight_hh, const Tensor* bias_ih,
                const Tensor* bias_hh, bool use_relu, Kernel how) {
    const TunedScope tuned("rnn_cell", gpu_use, how, {x, h, weight_ih, weight_hh, optional_input(bias_ih), optional_input(bias_hh)}, {{"relu", use_relu, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { rnn_cell(in[0], in[1], in[2], in[3], optional_arg(in[4]), optional_arg(in[5]), use_relu, k); });
    how = tuned.how;
    Tensor a, b;
    cell_projections("rnn_cell", x, h, weight_ih, weight_hh, bias_ih, bias_hh, 1, a, b, how);
    const Tensor s = add(a, b, how);
    return use_relu ? relu(s, how) : tanh(s, how);
}

LstmState lstm_cell(const Tensor& x, const Tensor& h, const Tensor& c, const Tensor& weight_ih, const Tensor& weight_hh,
                    const Tensor* bias_ih, const Tensor* bias_hh, Kernel how) {
    const TunedScope tuned("lstm_cell", gpu_use, how, {x, h, c, weight_ih, weight_hh, optional_input(bias_ih), optional_input(bias_hh)}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { lstm_cell(in[0], in[1], in[2], in[3], in[4], optional_arg(in[5]), optional_arg(in[6]), k); });
    how = tuned.how;
    Tensor a, b;
    cell_projections("lstm_cell", x, h, weight_ih, weight_hh, bias_ih, bias_hh, 4, a, b, how);
    require_shape("lstm_cell", "c", c, h.shape);
    const std::vector<Tensor> g = split(add(a, b, how), h.shape[1], 1); // i, f, g, o
    const Tensor next_c = add(mul(sigmoid(g[1], how), c, how), mul(sigmoid(g[0], how), tanh(g[2], how), how), how);
    return {mul(sigmoid(g[3], how), tanh(next_c, how), how), next_c};
}

Tensor gru_cell(const Tensor& x, const Tensor& h, const Tensor& weight_ih, const Tensor& weight_hh, const Tensor* bias_ih,
                const Tensor* bias_hh, Kernel how) {
    const TunedScope tuned("gru_cell", gpu_use, how, {x, h, weight_ih, weight_hh, optional_input(bias_ih), optional_input(bias_hh)}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { gru_cell(in[0], in[1], in[2], in[3], optional_arg(in[4]), optional_arg(in[5]), k); });
    how = tuned.how;
    Tensor a, b;
    cell_projections("gru_cell", x, h, weight_ih, weight_hh, bias_ih, bias_hh, 3, a, b, how);
    const std::vector<Tensor> gi = split(a, h.shape[1], 1), gh = split(b, h.shape[1], 1); // r, z, n
    const Tensor r = sigmoid(add(gi[0], gh[0], how), how), z = sigmoid(add(gi[1], gh[1], how), how);
    const Tensor n = tanh(add(gi[2], mul(r, gh[2], how), how), how);
    return add(n, mul(z, sub(h, n, how), how), how); // (1 - z) n + z h
}

Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor* mask, bool causal, float scale, Kernel how) {
    const TunedScope tuned("attention", gpu_use, how, {q, k, v, optional_input(mask)}, {{"causal", causal, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { attention(in[0], in[1], in[2], optional_arg(in[3]), causal, scale, k); });
    how = tuned.how;
    for (const auto& [name, t] : {std::pair<const char*, const Tensor*>{"q", &q}, {"k", &k}, {"v", &v}}) {
        require_dtype("attention", name, *t, {DType::f32});
        require_rank_at_least("attention", name, *t, 2);
    }
    const int r = rank(q);
    const int64_t l = q.shape[size_t(r) - 2], d = q.shape.back(), s = k.shape[size_t(r) - 2];
    const bool fits = rank(k) == r && rank(v) == r && k.shape.back() == d && v.shape[size_t(r) - 2] == s &&
                      std::equal(q.shape.begin(), q.shape.end() - 2, k.shape.begin()) &&
                      std::equal(q.shape.begin(), q.shape.end() - 2, v.shape.begin());
    if (!fits) {
        op_error("attention", "q " + shape_text(q.shape) + ", k " + shape_text(k.shape) + " and v " + shape_text(v.shape) +
                                  " must be [..., L, D], [..., S, D] and [..., S, Dv]");
    }
    Kernel on = how;
    on.device = op_device("attention", how.device, {{"q", &q}, {"k", &k}, {"v", &v}, {"mask", mask}});
    GemmKernel g;
    g.device = on.device;
    const int64_t dv = v.shape.back();
    const Tensor q3 = reshape(q, {-1, l, d}), k3 = reshape(k, {-1, s, d}), v3 = reshape(v, {-1, s, dv});
    const float factor = scale != 0 ? scale : float(1 / std::sqrt(double(d)));
    if (!mask && gpu_matrix_units(on.device) && d <= 64 && dv <= 64 && q3.shape[0] * l * s < (int64_t(1) << 31)) {
        // One kernel that never stores the [L, S] scores.
        Shape out_shape(q.shape.begin(), q.shape.end() - 1);
        out_shape.push_back(dv);
        return reshape(gpu_attention(contiguous(q3, on), contiguous(k3, on), contiguous(v3, on), causal, factor, on), out_shape);
    }
    Tensor scores = gemm_strided_batched(q3, k3, nullptr, {.alpha = factor, .trans_b = true}, g); // [B, L, S]
    if (mask) {
        Shape scores_shape(q.shape.begin(), q.shape.end() - 2);
        scores_shape.push_back(l);
        scores_shape.push_back(s);
        const Tensor hidden = scalar_on(-INFINITY, DType::f32, on.device);
        Tensor m = mask->dtype == DType::boolean ? where(*mask, scalar_on(0, DType::f32, on.device), hidden, on) : *mask;
        scores = add(scores, reshape(contiguous(broadcast_to(m, scores_shape), on), scores.shape), on);
    }
    if (causal && on.device.kind != DeviceKind::cpu) { // the mask inside the softmax kernel: no mask tensor
        const Tensor probs = gpu_rows(RowsOp::softmax, contiguous(scores, on), s, {.causal_l = l, .causal_shift = s - l}, 0, on);
        Shape out_shape(q.shape.begin(), q.shape.end() - 1);
        out_shape.push_back(dv);
        return reshape(gemm_strided_batched(probs, v3, nullptr, {}, g), out_shape);
    }
    if (causal) { // -inf where key j comes after query i (j > i + S - L), made where the scores are
        const Tensor i = reshape(arange(0, double(l), 1, DType::i64, on.device), {l, 1});
        const Tensor j = reshape(arange(0, double(s), 1, DType::i64, on.device), {1, s});
        const Tensor after = gt(sub(j, i, on), scalar_on(double(s - l), DType::i64, on.device), on);
        scores = add(scores, where(after, scalar_on(-INFINITY, DType::f32, on.device), scalar_on(0, DType::f32, on.device), on), on);
    }
    Shape out_shape(q.shape.begin(), q.shape.end() - 1);
    out_shape.push_back(dv);
    return reshape(gemm_strided_batched(softmax(scores, -1, on), v3, nullptr, {}, g), out_shape);
}

} // namespace mensurflow
