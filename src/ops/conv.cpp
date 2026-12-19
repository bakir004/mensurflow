// Validation and dispatch for convolution. Kernels receive contiguous NCHW tensors and the stride
// and padding in OpArgs; the conventions are in include/mensurflow/ops/conv.hpp.
#include "mensurflow/ops/conv.hpp"

#include "core/autograd.hpp"
#include "core/dispatcher.hpp"
#include "mensurflow/ops/elementwise.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace mensurflow {

namespace {

std::string pair_string(Size2d pair) {
    return "{" + std::to_string(pair[0]) + ", " + std::to_string(pair[1]) + "}";
}

void require_tensor(const Tensor& t, const std::string& op, const char* name, int rank) {
    if (!t.defined()) {
        throw std::invalid_argument(op + ": " + name + " is an undefined tensor");
    }
    if (t.dim() != rank) {
        throw std::invalid_argument(op + ": " + name + " must be " + std::to_string(rank) +
                                    "-D, got shape " + to_string(t.shape()));
    }
}

void require_same(const Tensor& a, const Tensor& b, const std::string& op) {
    if (a.dtype() != b.dtype()) {
        throw std::invalid_argument(op + ": dtypes differ (" + dtype_name(a.dtype()) + " and " +
                                    dtype_name(b.dtype()) + ")");
    }
    if (a.device() != b.device()) {
        throw std::invalid_argument(op + ": tensors are on " + to_string(a.device()) + " and " +
                                    to_string(b.device()) + "; move one with Tensor::to()");
    }
}

void require_shape(const Shape& shape, const std::string& op, const char* name) {
    if (shape.size() != 4) {
        throw std::invalid_argument(op + ": " + name + " must have 4 dimensions, got " +
                                    to_string(shape));
    }
    for (std::int64_t size : shape) {
        if (size < 0) {
            throw std::invalid_argument(op + ": " + name + " has a negative size " +
                                        to_string(shape));
        }
    }
}

void require_window(Size2d stride, Size2d padding, const std::string& op) {
    if (stride[0] < 1 || stride[1] < 1) {
        throw std::invalid_argument(op + ": stride must be at least 1, got " + pair_string(stride));
    }
    if (padding[0] < 0 || padding[1] < 0) {
        throw std::invalid_argument(op + ": padding must be non-negative, got " +
                                    pair_string(padding));
    }
}

// floor((size + 2 * pad - kernel) / stride) + 1, or invalid_argument if that is below 1.
std::int64_t output_size(std::int64_t size, std::int64_t kernel, std::int64_t stride,
                         std::int64_t pad, const std::string& op, const char* dimension) {
    if (kernel < 1) {
        throw std::invalid_argument(op + ": kernel " + dimension + " must be at least 1");
    }
    const std::int64_t span = size + 2 * pad - kernel;
    if (span < 0) {
        throw std::invalid_argument(op + ": kernel " + dimension + " " + std::to_string(kernel) +
                                    " is larger than the padded input (" +
                                    std::to_string(size) + " + 2 * " + std::to_string(pad) + ")");
    }
    return span / stride + 1;
}

// The output shape [N, C_out, H_out, W_out] of a convolution of an input_shape input with a
// weight_shape weight; checks that the channels agree.
Shape conv_output_shape(const Shape& input_shape, const Shape& weight_shape, Size2d stride,
                        Size2d padding, const std::string& op) {
    require_window(stride, padding, op);
    if (weight_shape[1] != input_shape[1]) {
        throw std::invalid_argument(op + ": input has " + std::to_string(input_shape[1]) +
                                    " channels, the weight expects " +
                                    std::to_string(weight_shape[1]) + " (groups must be 1)");
    }
    return {input_shape[0], weight_shape[0],
            output_size(input_shape[2], weight_shape[2], stride[0], padding[0], op, "height"),
            output_size(input_shape[3], weight_shape[3], stride[1], padding[1], op, "width")};
}

void require_grad_shape(const Tensor& grad_output, const Shape& expected, const std::string& op) {
    if (grad_output.shape() != expected) {
        throw std::invalid_argument(op + ": grad_output has shape " +
                                    to_string(grad_output.shape()) + ", expected " +
                                    to_string(expected));
    }
}

detail::OpArgs window_args(std::vector<Tensor> inputs, Tensor out, Size2d stride,
                           Size2d padding) {
    detail::OpArgs args{std::move(inputs), {std::move(out)}};
    args.stride = {stride[0], stride[1]};
    args.padding = {padding[0], padding[1]};
    return args;
}

bool is_plain(Size2d dilation, std::int64_t groups) {
    return dilation[0] == 1 && dilation[1] == 1 && groups == 1;
}

// floor((size + 2 * pad - dilation * (kernel - 1) - 1) / stride) + 1, or invalid_argument if that
// is below 1.
std::int64_t dilated_output_size(std::int64_t size, std::int64_t kernel, std::int64_t stride,
                                 std::int64_t pad, std::int64_t dilation, const std::string& op,
                                 const char* dimension) {
    if (kernel < 1) {
        throw std::invalid_argument(op + ": kernel " + dimension + " must be at least 1");
    }
    const std::int64_t span = size + 2 * pad - dilation * (kernel - 1) - 1;
    if (span < 0) {
        throw std::invalid_argument(op + ": dilated kernel " + dimension + " " +
                                    std::to_string(dilation * (kernel - 1) + 1) +
                                    " is larger than the padded input (" + std::to_string(size) +
                                    " + 2 * " + std::to_string(pad) + ")");
    }
    return span / stride + 1;
}

// The output shape of a convolution with dilation and groups; checks the channel counts.
Shape grouped_output_shape(const Shape& input_shape, const Shape& weight_shape, Size2d stride,
                           Size2d padding, Size2d dilation, std::int64_t groups,
                           const std::string& op) {
    require_window(stride, padding, op);
    if (dilation[0] < 1 || dilation[1] < 1) {
        throw std::invalid_argument(op + ": dilation must be at least 1, got " +
                                    pair_string(dilation));
    }
    if (groups < 1) {
        throw std::invalid_argument(op + ": groups must be at least 1, got " +
                                    std::to_string(groups));
    }
    if (input_shape[1] % groups != 0 || weight_shape[0] % groups != 0) {
        throw std::invalid_argument(op + ": groups = " + std::to_string(groups) +
                                    " must divide C_in = " + std::to_string(input_shape[1]) +
                                    " and C_out = " + std::to_string(weight_shape[0]));
    }
    if (weight_shape[1] * groups != input_shape[1]) {
        throw std::invalid_argument(op + ": input has " + std::to_string(input_shape[1]) +
                                    " channels, the weight expects " +
                                    std::to_string(weight_shape[1]) + " per group times " +
                                    std::to_string(groups) + " groups");
    }
    return {input_shape[0], weight_shape[0],
            dilated_output_size(input_shape[2], weight_shape[2], stride[0], padding[0],
                                dilation[0], op, "height"),
            dilated_output_size(input_shape[3], weight_shape[3], stride[1], padding[1],
                                dilation[1], op, "width")};
}

detail::OpArgs grouped_args(std::vector<Tensor> inputs, Tensor out, Size2d stride,
                            Size2d padding, Size2d dilation, std::int64_t groups) {
    detail::OpArgs args = window_args(std::move(inputs), std::move(out), stride, padding);
    args.dilation = {dilation[0], dilation[1]};
    args.groups = groups;
    return args;
}

// A pooling window with the default stride resolved.
struct PoolWindow {
    Size2d kernel, stride, padding;
};

PoolWindow pool_window(Size2d kernel, Size2d stride, Size2d padding, const std::string& op) {
    if (kernel[0] < 1 || kernel[1] < 1) {
        throw std::invalid_argument(op + ": kernel_size must be at least 1, got " +
                                    pair_string(kernel));
    }
    if (stride[0] == 0 && stride[1] == 0) {
        stride = kernel;
    }
    require_window(stride, padding, op);
    if (padding[0] > kernel[0] / 2 || padding[1] > kernel[1] / 2) {
        throw std::invalid_argument(op + ": padding " + pair_string(padding) +
                                    " must be at most half of kernel_size " + pair_string(kernel));
    }
    return {kernel, stride, padding};
}

// [N, C, H_out, W_out] for an input of shape x [N, C, H, W]; H and W must be at least 1.
Shape pool_output_shape(const Shape& x, const PoolWindow& window, const std::string& op) {
    if (x[2] < 1 || x[3] < 1) {
        throw std::invalid_argument(op + ": input height and width must be at least 1, got " +
                                    to_string(x));
    }
    return {x[0], x[1],
            output_size(x[2], window.kernel[0], window.stride[0], window.padding[0], op, "height"),
            output_size(x[3], window.kernel[1], window.stride[1], window.padding[1], op, "width")};
}

detail::OpArgs pool_args(std::vector<Tensor> inputs, std::vector<Tensor> outputs,
                         const PoolWindow& window) {
    detail::OpArgs args{std::move(inputs), std::move(outputs)};
    args.kernel_size = {window.kernel[0], window.kernel[1]};
    args.stride = {window.stride[0], window.stride[1]};
    args.padding = {window.padding[0], window.padding[1]};
    return args;
}

} // namespace

Tensor conv2d(const Tensor& x, const Tensor& weight, const Tensor* bias, Size2d stride,
              Size2d padding, Size2d dilation, std::int64_t groups, Execution execution) {
    const std::string op = "conv2d";
    require_tensor(x, op, "x", 4);
    require_tensor(weight, op, "weight", 4);
    require_same(x, weight, op);
    if (bias != nullptr) {
        require_tensor(*bias, op, "bias", 1);
        require_same(x, *bias, op);
        if (bias->size(0) != weight.size(0)) {
            throw std::invalid_argument("conv2d: bias has " + std::to_string(bias->size(0)) +
                                        " elements, expected C_out = " +
                                        std::to_string(weight.size(0)));
        }
    }
    const bool plain = is_plain(dilation, groups);
    const Shape out_shape =
        plain ? conv_output_shape(x.shape(), weight.shape(), stride, padding, op)
              : grouped_output_shape(x.shape(), weight.shape(), stride, padding, dilation, groups,
                                     op);
    Tensor out = Tensor::empty(out_shape, x.dtype(), x.device());
    std::vector<Tensor> inputs{x.contiguous(), weight.contiguous()};
    if (bias != nullptr) {
        inputs.push_back(bias->contiguous());
    }
    if (plain) {
        detail::dispatch(detail::OpId::Conv2d,
                         window_args(std::move(inputs), out, stride, padding), execution);
    } else {
        detail::dispatch(detail::OpId::Conv2dGrouped,
                         grouped_args(std::move(inputs), out, stride, padding, dilation, groups),
                         execution);
    }

    const bool bias_grad = bias != nullptr && bias->requires_grad();
    if (x.requires_grad() || weight.requires_grad() || bias_grad) {
        std::vector<Tensor> parents{x, weight};
        const Tensor saved_bias = bias != nullptr ? *bias : Tensor();
        if (bias != nullptr) {
            parents.push_back(*bias);
        }
        detail::AutogradAccess::record(
            out, std::move(parents),
            [x, weight, saved_bias, stride, padding, dilation, groups,
             execution](const Tensor& gradient) {
                detail::autograd::NoGradGuard guard;
                if (x.requires_grad()) {
                    detail::autograd::propagate(
                        x, conv2d_backward_data(gradient, weight, x.shape(), stride, padding,
                                                dilation, groups, execution));
                }
                if (weight.requires_grad()) {
                    detail::autograd::propagate(
                        weight, conv2d_backward_weight(gradient, x, weight.shape(), stride,
                                                       padding, dilation, groups, execution));
                }
                if (saved_bias.defined() && saved_bias.requires_grad()) {
                    detail::autograd::propagate(saved_bias,
                                                conv2d_backward_bias(gradient, execution));
                }
            });
    }
    return out;
}

Tensor conv2d_backward_data(const Tensor& grad_output, const Tensor& weight,
                            const Shape& input_shape, Size2d stride, Size2d padding,
                            Execution execution) {
    const std::string op = "conv2d_backward_data";
    require_tensor(grad_output, op, "grad_output", 4);
    require_tensor(weight, op, "weight", 4);
    require_same(grad_output, weight, op);
    require_shape(input_shape, op, "input_shape");
    require_grad_shape(grad_output,
                       conv_output_shape(input_shape, weight.shape(), stride, padding, op), op);
    Tensor out = Tensor::empty(input_shape, grad_output.dtype(), grad_output.device());
    detail::dispatch(detail::OpId::Conv2dBackwardData,
                     window_args({grad_output.contiguous(), weight.contiguous()}, out, stride,
                                 padding),
                     execution);
    return out;
}

Tensor conv2d_backward_weight(const Tensor& grad_output, const Tensor& x,
                              const Shape& weight_shape, Size2d stride, Size2d padding,
                              Execution execution) {
    const std::string op = "conv2d_backward_weight";
    require_tensor(grad_output, op, "grad_output", 4);
    require_tensor(x, op, "x", 4);
    require_same(grad_output, x, op);
    require_shape(weight_shape, op, "weight_shape");
    require_grad_shape(grad_output, conv_output_shape(x.shape(), weight_shape, stride, padding, op),
                       op);
    Tensor out = Tensor::empty(weight_shape, grad_output.dtype(), grad_output.device());
    detail::dispatch(detail::OpId::Conv2dBackwardWeight,
                     window_args({grad_output.contiguous(), x.contiguous()}, out, stride, padding),
                     execution);
    return out;
}

Tensor conv2d_backward_bias(const Tensor& grad_output, Execution execution) {
    require_tensor(grad_output, "conv2d_backward_bias", "grad_output", 4);
    Tensor out = Tensor::empty({grad_output.size(1)}, grad_output.dtype(), grad_output.device());
    detail::dispatch(detail::OpId::Conv2dBackwardBias, {{grad_output.contiguous()}, {out}},
                     execution);
    return out;
}

MaxPool2dResult max_pool2d(const Tensor& x, Size2d kernel_size, Size2d stride, Size2d padding,
                           Execution execution) {
    const std::string op = "max_pool2d";
    require_tensor(x, op, "x", 4);
    const PoolWindow window = pool_window(kernel_size, stride, padding, op);
    const Shape out_shape = pool_output_shape(x.shape(), window, op);
    Tensor out = Tensor::empty(out_shape, x.dtype(), x.device());
    Tensor indices = Tensor::empty(out_shape, DType::I64, x.device());
    detail::dispatch(detail::OpId::MaxPool2d, pool_args({x.contiguous()}, {out, indices}, window),
                     execution);
    if (x.requires_grad() && detail::autograd::enabled()) {
        // A private copy: the caller may change the returned indices before backward runs.
        const Tensor saved = Tensor::from_vector(indices.to_vector<std::int64_t>(), out_shape,
                                                 indices.device());
        detail::AutogradAccess::record(out, {x}, [x, saved, execution](const Tensor& gradient) {
            detail::autograd::NoGradGuard guard;
            detail::autograd::propagate(x,
                                        max_pool2d_backward(gradient, saved, x.shape(), execution));
        });
    }
    return {out, indices};
}

Tensor max_pool2d_backward(const Tensor& grad_output, const Tensor& indices,
                           const Shape& input_shape, Execution execution) {
    const std::string op = "max_pool2d_backward";
    require_tensor(grad_output, op, "grad_output", 4);
    require_tensor(indices, op, "indices", 4);
    if (indices.dtype() != DType::I64) {
        throw std::invalid_argument(op + ": indices must be I64, got " +
                                    dtype_name(indices.dtype()));
    }
    if (indices.device() != grad_output.device()) {
        throw std::invalid_argument(op + ": grad_output and indices are on different devices");
    }
    if (indices.shape() != grad_output.shape()) {
        throw std::invalid_argument(op + ": indices have shape " + to_string(indices.shape()) +
                                    ", grad_output " + to_string(grad_output.shape()));
    }
    require_shape(input_shape, op, "input_shape");
    if (input_shape[0] != grad_output.size(0) || input_shape[1] != grad_output.size(1)) {
        throw std::invalid_argument(op + ": input_shape " + to_string(input_shape) +
                                    " does not match grad_output " +
                                    to_string(grad_output.shape()) + " in N and C");
    }
    // Checked here: the kernel writes where the indices point.
    const std::int64_t plane = input_shape[2] * input_shape[3];
    for (const std::int64_t index : indices.to_vector<std::int64_t>()) {
        if (index < 0 || index >= plane) {
            throw std::invalid_argument(op + ": index " + std::to_string(index) +
                                        " is outside the [H, W] plane of " +
                                        std::to_string(plane) + " cells");
        }
    }
    Tensor out = Tensor::empty(input_shape, grad_output.dtype(), grad_output.device());
    detail::dispatch(detail::OpId::MaxPool2dBackward,
                     {{grad_output.contiguous(), indices.contiguous()}, {out}}, execution);
    return out;
}

Tensor avg_pool2d(const Tensor& x, Size2d kernel_size, Size2d stride, Size2d padding,
                  Execution execution) {
    const std::string op = "avg_pool2d";
    require_tensor(x, op, "x", 4);
    const PoolWindow window = pool_window(kernel_size, stride, padding, op);
    Tensor out = Tensor::empty(pool_output_shape(x.shape(), window, op), x.dtype(), x.device());
    detail::dispatch(detail::OpId::AvgPool2d, pool_args({x.contiguous()}, {out}, window),
                     execution);
    if (x.requires_grad()) {
        detail::AutogradAccess::record(
            out, {x}, [x, window, execution](const Tensor& gradient) {
                detail::autograd::NoGradGuard guard;
                detail::autograd::propagate(
                    x, avg_pool2d_backward(gradient, x.shape(), window.kernel, window.stride,
                                           window.padding, execution));
            });
    }
    return out;
}

Tensor avg_pool2d_backward(const Tensor& grad_output, const Shape& input_shape,
                           Size2d kernel_size, Size2d stride, Size2d padding,
                           Execution execution) {
    const std::string op = "avg_pool2d_backward";
    require_tensor(grad_output, op, "grad_output", 4);
    require_shape(input_shape, op, "input_shape");
    const PoolWindow window = pool_window(kernel_size, stride, padding, op);
    require_grad_shape(grad_output, pool_output_shape(input_shape, window, op), op);
    Tensor out = Tensor::empty(input_shape, grad_output.dtype(), grad_output.device());
    detail::dispatch(detail::OpId::AvgPool2dBackward,
                     pool_args({grad_output.contiguous()}, {out}, window), execution);
    return out;
}

// ---- Convolution with dilation and groups, conv1d, conv_transpose2d --------------------------

Tensor conv2d_backward_data(const Tensor& grad_output, const Tensor& weight,
                            const Shape& input_shape, Size2d stride, Size2d padding,
                            Size2d dilation, std::int64_t groups, Execution execution) {
    if (is_plain(dilation, groups)) {
        return conv2d_backward_data(grad_output, weight, input_shape, stride, padding, execution);
    }
    const std::string op = "conv2d_backward_data";
    require_tensor(grad_output, op, "grad_output", 4);
    require_tensor(weight, op, "weight", 4);
    require_same(grad_output, weight, op);
    require_shape(input_shape, op, "input_shape");
    require_grad_shape(grad_output,
                       grouped_output_shape(input_shape, weight.shape(), stride, padding,
                                            dilation, groups, op),
                       op);
    Tensor out = Tensor::empty(input_shape, grad_output.dtype(), grad_output.device());
    detail::dispatch(detail::OpId::Conv2dGroupedBackwardData,
                     grouped_args({grad_output.contiguous(), weight.contiguous()}, out, stride,
                                  padding, dilation, groups),
                     execution);
    return out;
}

Tensor conv2d_backward_weight(const Tensor& grad_output, const Tensor& x,
                              const Shape& weight_shape, Size2d stride, Size2d padding,
                              Size2d dilation, std::int64_t groups, Execution execution) {
    if (is_plain(dilation, groups)) {
        return conv2d_backward_weight(grad_output, x, weight_shape, stride, padding, execution);
    }
    const std::string op = "conv2d_backward_weight";
    require_tensor(grad_output, op, "grad_output", 4);
    require_tensor(x, op, "x", 4);
    require_same(grad_output, x, op);
    require_shape(weight_shape, op, "weight_shape");
    require_grad_shape(grad_output,
                       grouped_output_shape(x.shape(), weight_shape, stride, padding, dilation,
                                            groups, op),
                       op);
    Tensor out = Tensor::empty(weight_shape, grad_output.dtype(), grad_output.device());
    detail::dispatch(detail::OpId::Conv2dGroupedBackwardWeight,
                     grouped_args({grad_output.contiguous(), x.contiguous()}, out, stride,
                                  padding, dilation, groups),
                     execution);
    return out;
}

Tensor conv1d(const Tensor& x, const Tensor& weight, const Tensor* bias, std::int64_t stride,
              std::int64_t padding, std::int64_t dilation, std::int64_t groups,
              Execution execution) {
    const std::string op = "conv1d";
    require_tensor(x, op, "x", 3);
    require_tensor(weight, op, "weight", 3);
    // [N, C, L] as [N, C, 1, L]: a 2-D convolution with a kernel of height 1. The views record
    // autograd, so gradients reach x and weight through conv2d's.
    const Tensor y = conv2d(x.unsqueeze(2), weight.unsqueeze(2), bias, {1, stride}, {0, padding},
                            {1, dilation}, groups, execution);
    return y.view({y.size(0), y.size(1), y.size(3)});
}

Tensor conv_transpose1d(const Tensor& x, const Tensor& weight, const Tensor* bias,
                        std::int64_t stride, std::int64_t padding,
                        std::int64_t output_padding, std::int64_t dilation,
                        std::int64_t groups, Execution execution) {
    require_tensor(x, "conv_transpose1d", "x", 3);
    require_tensor(weight, "conv_transpose1d", "weight", 3);
    const Tensor y = conv_transpose2d(x.unsqueeze(2), weight.unsqueeze(2), bias,
                                     {1, stride}, {0, padding}, {0, output_padding},
                                     {1, dilation}, groups, execution);
    return y.view({y.size(0), y.size(1), y.size(3)});
}

Tensor conv_transpose2d(const Tensor& x, const Tensor& weight, const Tensor* bias, Size2d stride,
                        Size2d padding, Size2d output_padding, Size2d dilation,
                        std::int64_t groups, Execution execution) {
    const std::string op = "conv_transpose2d";
    require_tensor(x, op, "x", 4);
    require_tensor(weight, op, "weight", 4);
    require_same(x, weight, op);
    require_window(stride, padding, op);
    if (dilation[0] < 1 || dilation[1] < 1 || groups < 1) {
        throw std::invalid_argument(op + ": dilation and groups must be at least 1");
    }
    if (output_padding[0] < 0 || output_padding[1] < 0 || output_padding[0] >= stride[0] ||
        output_padding[1] >= stride[1]) {
        throw std::invalid_argument(op + ": output_padding " + pair_string(output_padding) +
                                    " must be non-negative and smaller than the stride " +
                                    pair_string(stride));
    }
    if (weight.size(0) != x.size(1)) {
        throw std::invalid_argument(op + ": x has " + std::to_string(x.size(1)) +
                                    " channels, the weight [C_in, C_out / groups, kH, kW] has " +
                                    std::to_string(weight.size(0)));
    }
    if (x.size(1) % groups != 0) {
        throw std::invalid_argument(op + ": groups must divide C_in");
    }
    const std::int64_t c_out = weight.size(1) * groups;
    auto size = [&](int d) {
        const auto k = static_cast<std::size_t>(d);
        return (x.size(d + 2) - 1) * stride[k] - 2 * padding[k] +
               dilation[k] * (weight.size(d + 2) - 1) + output_padding[k] + 1;
    };
    const Shape out_shape{x.size(0), c_out, size(0), size(1)};
    if (out_shape[2] < 1 || out_shape[3] < 1) {
        throw std::invalid_argument(op + ": the output would be " + to_string(out_shape));
    }
    if (bias != nullptr) {
        require_tensor(*bias, op, "bias", 1);
        require_same(x, *bias, op);
        if (bias->size(0) != c_out) {
            throw std::invalid_argument(op + ": bias has " + std::to_string(bias->size(0)) +
                                        " elements, expected C_out = " + std::to_string(c_out));
        }
    }
    // The transposed convolution is the data gradient of the convolution that maps the output's
    // shape to x's shape with this weight ([C_in, C_out / groups, ...] is that convolution's
    // [C_out, C_in / groups, ...]).
    Tensor out;
    {
        detail::autograd::NoGradGuard guard;
        out = conv2d_backward_data(x, weight, out_shape, stride, padding, dilation, groups,
                                   execution);
        if (bias != nullptr) {
            out = add(out, bias->contiguous().view({1, c_out, 1, 1}), execution);
        }
    }
    const bool bias_grad = bias != nullptr && bias->requires_grad();
    if (x.requires_grad() || weight.requires_grad() || bias_grad) {
        std::vector<Tensor> parents{x, weight};
        const Tensor saved_bias = bias != nullptr ? *bias : Tensor();
        if (bias != nullptr) {
            parents.push_back(*bias);
        }
        detail::AutogradAccess::record(
            out, std::move(parents),
            [x, weight, saved_bias, stride, padding, dilation, groups,
             execution](const Tensor& gradient) {
                detail::autograd::NoGradGuard guard;
                if (x.requires_grad()) {
                    detail::autograd::propagate(x, conv2d(gradient, weight, nullptr, stride,
                                                          padding, dilation, groups, execution));
                }
                if (weight.requires_grad()) {
                    detail::autograd::propagate(
                        weight, conv2d_backward_weight(x, gradient, weight.shape(), stride,
                                                       padding, dilation, groups, execution));
                }
                if (saved_bias.defined() && saved_bias.requires_grad()) {
                    detail::autograd::propagate(saved_bias,
                                                conv2d_backward_bias(gradient, execution));
                }
            });
    }
    return out;
}

// ---- Adaptive and global pooling -----------------------------------------------------------

namespace {

void require_image(const Tensor& x, const std::string& op) {
    require_tensor(x, op, "x", 4);
    if (x.dtype() != DType::F32) {
        throw std::invalid_argument(op + ": only float32 is supported");
    }
    if (x.size(2) < 1 || x.size(3) < 1) {
        throw std::invalid_argument(op + ": input height and width must be at least 1, got " +
                                    to_string(x.shape()));
    }
}

void require_output_size(Size2d size, const std::string& op) {
    if (size[0] < 1 || size[1] < 1) {
        throw std::invalid_argument(op + ": output size must be at least 1, got " +
                                    pair_string(size));
    }
}

void require_input_shape(const Shape& input_shape, const Tensor& grad_output,
                         const std::string& op) {
    require_shape(input_shape, op, "input_shape");
    if (input_shape[0] != grad_output.size(0) || input_shape[1] != grad_output.size(1) ||
        input_shape[2] < 1 || input_shape[3] < 1) {
        throw std::invalid_argument(op + ": input_shape " + to_string(input_shape) +
                                    " does not match grad_output " +
                                    to_string(grad_output.shape()));
    }
}

} // namespace

Tensor adaptive_avg_pool2d(const Tensor& x, Size2d output_size, Execution execution) {
    const std::string op = "adaptive_avg_pool2d";
    require_image(x, op);
    require_output_size(output_size, op);
    Tensor out = Tensor::empty({x.size(0), x.size(1), output_size[0], output_size[1]}, x.dtype(),
                               x.device());
    detail::dispatch(detail::OpId::AdaptiveAvgPool2d, {{x.contiguous()}, {out}}, execution);
    if (x.requires_grad()) {
        detail::AutogradAccess::record(out, {x}, [x, execution](const Tensor& gradient) {
            detail::autograd::NoGradGuard guard;
            detail::autograd::propagate(
                x, adaptive_avg_pool2d_backward(gradient, x.shape(), execution));
        });
    }
    return out;
}

Tensor adaptive_avg_pool2d_backward(const Tensor& grad_output, const Shape& input_shape,
                                    Execution execution) {
    const std::string op = "adaptive_avg_pool2d_backward";
    require_tensor(grad_output, op, "grad_output", 4);
    require_input_shape(input_shape, grad_output, op);
    require_output_size({grad_output.size(2), grad_output.size(3)}, op);
    Tensor out = Tensor::empty(input_shape, grad_output.dtype(), grad_output.device());
    detail::dispatch(detail::OpId::AdaptiveAvgPool2dBackward, {{grad_output.contiguous()}, {out}},
                     execution);
    return out;
}

Tensor global_avg_pool2d(const Tensor& x, Execution execution) {
    return adaptive_avg_pool2d(x, {1, 1}, execution);
}

MaxPool2dResult global_max_pool2d(const Tensor& x, Execution execution) {
    const std::string op = "global_max_pool2d";
    require_image(x, op);
    const Shape out_shape{x.size(0), x.size(1), 1, 1};
    Tensor out = Tensor::empty(out_shape, x.dtype(), x.device());
    Tensor indices = Tensor::empty(out_shape, DType::I64, x.device());
    detail::dispatch(detail::OpId::GlobalMaxPool2d, {{x.contiguous()}, {out, indices}},
                     execution);
    if (x.requires_grad() && detail::autograd::enabled()) {
        Tensor saved = Tensor::empty(out_shape, DType::I64, x.device());
        saved.copy_from(indices);
        detail::AutogradAccess::record(out, {x}, [x, saved, execution](const Tensor& gradient) {
            detail::autograd::NoGradGuard guard;
            detail::autograd::propagate(
                x, global_max_pool2d_backward(gradient, saved, x.shape(), execution));
        });
    }
    return {out, indices};
}

Tensor global_max_pool2d_backward(const Tensor& grad_output, const Tensor& indices,
                                  const Shape& input_shape, Execution execution) {
    const std::string op = "global_max_pool2d_backward";
    require_tensor(grad_output, op, "grad_output", 4);
    require_input_shape(input_shape, grad_output, op);
    if (grad_output.size(2) != 1 || grad_output.size(3) != 1) {
        throw std::invalid_argument(op + ": grad_output must be [N, C, 1, 1]");
    }
    if (!indices.defined() || indices.dtype() != DType::I64 ||
        indices.shape() != grad_output.shape() || indices.device() != grad_output.device()) {
        throw std::invalid_argument(op + ": indices must be I64 with grad_output's shape");
    }
    const std::int64_t plane = input_shape[2] * input_shape[3];
    for (const std::int64_t index : indices.to_vector<std::int64_t>()) {
        if (index < 0 || index >= plane) {
            throw std::invalid_argument(op + ": index " + std::to_string(index) +
                                        " is outside the [H, W] plane");
        }
    }
    Tensor out = Tensor::empty(input_shape, grad_output.dtype(), grad_output.device());
    detail::dispatch(detail::OpId::GlobalMaxPool2dBackward,
                     {{grad_output.contiguous(), indices.contiguous()}, {out}}, execution);
    return out;
}

// ---- Upsampling ----------------------------------------------------------------------------

namespace {

Size2d scaled_size(const Tensor& x, double scale_factor, const std::string& op) {
    require_image(x, op);
    if (!(scale_factor > 0.0)) {
        throw std::invalid_argument(op + ": scale_factor must be positive");
    }
    return {static_cast<std::int64_t>(static_cast<double>(x.size(2)) * scale_factor),
            static_cast<std::int64_t>(static_cast<double>(x.size(3)) * scale_factor)};
}

Tensor upsample(detail::OpId op_id, const std::string& op, const Tensor& x, Size2d output_size,
                bool align_corners, Execution execution) {
    require_image(x, op);
    require_output_size(output_size, op);
    Tensor out = Tensor::empty({x.size(0), x.size(1), output_size[0], output_size[1]}, x.dtype(),
                               x.device());
    detail::OpArgs args{{x.contiguous()}, {out}};
    args.align_corners = align_corners;
    detail::dispatch(op_id, args, execution);
    return out;
}

Tensor upsample_backward(detail::OpId op_id, const std::string& op, const Tensor& grad_output,
                         const Shape& input_shape, bool align_corners, Execution execution) {
    require_tensor(grad_output, op, "grad_output", 4);
    require_input_shape(input_shape, grad_output, op);
    require_output_size({grad_output.size(2), grad_output.size(3)}, op);
    Tensor out = Tensor::empty(input_shape, grad_output.dtype(), grad_output.device());
    detail::OpArgs args{{grad_output.contiguous()}, {out}};
    args.align_corners = align_corners;
    detail::dispatch(op_id, args, execution);
    return out;
}

} // namespace

Tensor upsample_nearest2d(const Tensor& x, Size2d output_size, Execution execution) {
    Tensor out = upsample(detail::OpId::UpsampleNearest2d, "upsample_nearest2d", x, output_size,
                          false, execution);
    if (x.requires_grad()) {
        detail::AutogradAccess::record(out, {x}, [x, execution](const Tensor& gradient) {
            detail::autograd::NoGradGuard guard;
            detail::autograd::propagate(
                x, upsample_nearest2d_backward(gradient, x.shape(), execution));
        });
    }
    return out;
}

Tensor upsample_nearest2d(const Tensor& x, double scale_factor, Execution execution) {
    return upsample_nearest2d(x, scaled_size(x, scale_factor, "upsample_nearest2d"), execution);
}

Tensor upsample_nearest2d_backward(const Tensor& grad_output, const Shape& input_shape,
                                   Execution execution) {
    return upsample_backward(detail::OpId::UpsampleNearest2dBackward,
                             "upsample_nearest2d_backward", grad_output, input_shape, false,
                             execution);
}

Tensor upsample_bilinear2d(const Tensor& x, Size2d output_size, bool align_corners,
                           Execution execution) {
    Tensor out = upsample(detail::OpId::UpsampleBilinear2d, "upsample_bilinear2d", x, output_size,
                          align_corners, execution);
    if (x.requires_grad()) {
        detail::AutogradAccess::record(
            out, {x}, [x, align_corners, execution](const Tensor& gradient) {
                detail::autograd::NoGradGuard guard;
                detail::autograd::propagate(x, upsample_bilinear2d_backward(
                                                   gradient, x.shape(), align_corners, execution));
            });
    }
    return out;
}

Tensor upsample_bilinear2d(const Tensor& x, double scale_factor, bool align_corners,
                           Execution execution) {
    return upsample_bilinear2d(x, scaled_size(x, scale_factor, "upsample_bilinear2d"),
                               align_corners, execution);
}

Tensor upsample_bilinear2d_backward(const Tensor& grad_output, const Shape& input_shape,
                                    bool align_corners, Execution execution) {
    return upsample_backward(detail::OpId::UpsampleBilinear2dBackward,
                             "upsample_bilinear2d_backward", grad_output, input_shape,
                             align_corners, execution);
}

} // namespace mensurflow
