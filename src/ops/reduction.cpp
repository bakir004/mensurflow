#include "mensurflow/ops/reduction.hpp"

#include "core/autograd.hpp"
#include "core/dispatcher.hpp"
#include "mensurflow/ops/elementwise.hpp"

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace mensurflow {

namespace {

Tensor reduce(detail::OpId op, const Tensor& x, bool allow_empty, Execution execution) {
    const std::string name = detail::op_name(op);
    if (!x.defined()) {
        throw std::invalid_argument(name + ": undefined tensor");
    }
    if (!allow_empty && x.numel() == 0) {
        throw std::invalid_argument(name + ": cannot reduce an empty tensor");
    }
    // The CUDA kernels below read views directly. Packing here would stage via the host.
    const bool reads_strides = x.device().type == DeviceType::CUDA &&
                               (op == detail::OpId::Sum || op == detail::OpId::Mean ||
                                op == detail::OpId::Max || op == detail::OpId::Min);
    const Tensor input = reads_strides ? x : x.contiguous();
    Tensor out = Tensor::empty({}, x.dtype(), x.device());
    detail::dispatch(op, {{input}, {out}}, execution);
    if ((op == detail::OpId::Sum || op == detail::OpId::Mean) && x.requires_grad()) {
        detail::AutogradAccess::record(out, {x}, [x, op](const Tensor& gradient) {
            detail::autograd::NoGradGuard guard;
            const float scale =
                op == detail::OpId::Mean ? 1.0f / static_cast<float>(x.numel()) : 1.0f;
            detail::autograd::propagate(
                x, Tensor::full(x.shape(), gradient.item<float>() * scale, DType::F32, x.device()));
        });
    }
    return out;
}

} // namespace

Tensor sum(const Tensor& x, Execution execution) {
    return reduce(detail::OpId::Sum, x, true, execution);
}

Tensor mean(const Tensor& x, Execution execution) {
    return reduce(detail::OpId::Mean, x, false, execution);
}

Tensor max(const Tensor& x, Execution execution) {
    return reduce(detail::OpId::Max, x, false, execution);
}

Tensor min(const Tensor& x, Execution execution) {
    return reduce(detail::OpId::Min, x, false, execution);
}

Tensor prod(const Tensor& x, Execution execution) {
    return reduce(detail::OpId::Prod, x, true, execution);
}

Tensor reduce_axis(detail::OpId op, const Tensor& x, int axis, bool keepdim, Execution execution) {
    if (!x.defined()) {
        throw std::invalid_argument(std::string(detail::op_name(op)) + ": undefined tensor");
    }
    if (x.dim() == 0) {
        throw std::invalid_argument(std::string(detail::op_name(op)) +
                                    ": input must have a dimension");
    }
    const int normalized_axis = axis < 0 ? axis + x.dim() : axis;
    if (normalized_axis < 0 || normalized_axis >= x.dim()) {
        throw std::invalid_argument(std::string(detail::op_name(op)) + ": axis out of range");
    }
    if (x.size(normalized_axis) == 0 && op != detail::OpId::AxisSum &&
        op != detail::OpId::AxisProd) {
        throw std::invalid_argument(std::string(detail::op_name(op)) + ": axis is empty");
    }
    Shape output_shape = x.shape();
    if (keepdim) {
        output_shape[static_cast<std::size_t>(normalized_axis)] = 1;
    } else {
        output_shape.erase(output_shape.begin() + normalized_axis);
    }
    Tensor out = Tensor::empty(output_shape, x.dtype(), x.device());
    // CUDA maps each output to a strided input line directly, including broadcast views.
    const bool reads_strides = (op == detail::OpId::AxisSum || op == detail::OpId::AxisMean) &&
                               x.device().type == DeviceType::CUDA;
    const Tensor input = reads_strides ? x : x.contiguous();
    detail::OpArgs args{{input}, {out}};
    args.axis = normalized_axis;
    args.keepdim = keepdim;
    detail::dispatch(op, args, execution);
    if ((op == detail::OpId::AxisSum || op == detail::OpId::AxisMean ||
         op == detail::OpId::AxisMax) &&
        x.requires_grad()) {
        detail::AutogradAccess::record(
            out, {x}, [x, op, normalized_axis, keepdim](const Tensor& gradient) {
                detail::autograd::NoGradGuard guard;
                const auto input = x.to_vector<float>();
                const auto upstream = gradient.to_vector<float>();
                std::vector<float> result(input.size(), 0.0f);
                const std::int64_t width = x.size(normalized_axis);
                const std::int64_t inner = [&] {
                    std::int64_t value = 1;
                    for (int d = normalized_axis + 1; d < x.dim(); ++d) {
                        value *= x.size(d);
                    }
                    return value;
                }();
                const std::int64_t outer = x.numel() / (width * inner);
                for (std::int64_t o = 0; o < outer; ++o) {
                    for (std::int64_t i = 0; i < inner; ++i) {
                        const std::size_t output_index = static_cast<std::size_t>(o * inner + i);
                        const float upstream_value =
                            upstream[keepdim ? static_cast<std::size_t>((o * 1 + 0) * inner + i)
                                             : output_index];
                        std::int64_t selected = -1;
                        if (op == detail::OpId::AxisMax) {
                            float maximum = -std::numeric_limits<float>::infinity();
                            for (std::int64_t r = 0; r < width; ++r) {
                                const float value =
                                    input[static_cast<std::size_t>((o * width + r) * inner + i)];
                                if (value > maximum) {
                                    maximum = value;
                                    selected = r;
                                }
                            }
                        }
                        for (std::int64_t r = 0; r < width; ++r) {
                            if (op == detail::OpId::AxisMax && r != selected) {
                                continue;
                            }
                            const float scale = op == detail::OpId::AxisMean
                                                    ? 1.0f / static_cast<float>(width)
                                                    : 1.0f;
                            result[static_cast<std::size_t>((o * width + r) * inner + i)] =
                                upstream_value * scale;
                        }
                    }
                }
                detail::autograd::propagate(x, Tensor::from_vector(result, x.shape(), x.device()));
            });
    }
    return out;
}

Tensor sum(const Tensor& x, int axis, bool keepdim, Execution execution) {
    return reduce_axis(detail::OpId::AxisSum, x, axis, keepdim, execution);
}

Tensor mean(const Tensor& x, int axis, bool keepdim, Execution execution) {
    return reduce_axis(detail::OpId::AxisMean, x, axis, keepdim, execution);
}

Tensor max(const Tensor& x, int axis, bool keepdim, Execution execution) {
    return reduce_axis(detail::OpId::AxisMax, x, axis, keepdim, execution);
}

Tensor min(const Tensor& x, int axis, bool keepdim, Execution execution) {
    return reduce_axis(detail::OpId::AxisMin, x, axis, keepdim, execution);
}

Tensor prod(const Tensor& x, int axis, bool keepdim, Execution execution) {
    return reduce_axis(detail::OpId::AxisProd, x, axis, keepdim, execution);
}

namespace {

// argmax and argmin: the same validation (last axis only, non-empty) and an I64 result.
Tensor arg_reduce(detail::OpId op, const Tensor& x, int axis, Execution execution) {
    const std::string name = detail::op_name(op);
    if (!x.defined()) {
        throw std::invalid_argument(name + ": undefined tensor");
    }
    if (x.dim() == 0) {
        throw std::invalid_argument(name + ": input must have at least one dimension");
    }
    const int normalized_axis = axis < 0 ? axis + x.dim() : axis;
    if (normalized_axis != x.dim() - 1) {
        throw std::invalid_argument(name + ": only the last axis is supported");
    }
    const std::int64_t width = x.size(x.dim() - 1);
    if (width == 0) {
        throw std::invalid_argument(name + ": empty axis");
    }
    Shape output_shape(x.shape().begin(), x.shape().end() - 1);
    Tensor out = Tensor::empty(std::move(output_shape), DType::I64, x.device());
    const Tensor input = x.is_contiguous() ? x : x.contiguous();
    detail::dispatch(op, {{input}, {out}}, execution);
    return out;
}

} // namespace

Tensor argmax(const Tensor& x, int axis, Execution execution) {
    return arg_reduce(detail::OpId::Argmax, x, axis, execution);
}

Tensor argmin(const Tensor& x, int axis, Execution execution) {
    return arg_reduce(detail::OpId::Argmin, x, axis, execution);
}

namespace {

// Validation shared by var and std and their backward passes: returns the normalized axis and
// sets out_shape to the reduced shape.
int moment_axis(const std::string& name, const Tensor& x, int axis, bool keepdim,
                std::int64_t correction, Shape& out_shape) {
    if (!x.defined()) {
        throw std::invalid_argument(name + ": undefined tensor");
    }
    if (x.dim() == 0) {
        throw std::invalid_argument(name + ": input must have at least one dimension");
    }
    const int normalized_axis = axis < 0 ? axis + x.dim() : axis;
    if (normalized_axis < 0 || normalized_axis >= x.dim()) {
        throw std::invalid_argument(name + ": axis " + std::to_string(axis) +
                                    " out of range for " + std::to_string(x.dim()) +
                                    " dimensions");
    }
    if (correction < 0) {
        throw std::invalid_argument(name + ": correction must be non-negative, got " +
                                    std::to_string(correction));
    }
    out_shape = x.shape();
    if (keepdim) {
        out_shape[static_cast<std::size_t>(normalized_axis)] = 1;
    } else {
        out_shape.erase(out_shape.begin() + normalized_axis);
    }
    return normalized_axis;
}

detail::OpArgs moment_args(std::vector<Tensor> inputs, Tensor out, int axis,
                           std::int64_t correction) {
    detail::OpArgs args{std::move(inputs), {std::move(out)}};
    args.axis = axis;
    args.correction = correction;
    return args;
}

// The gradient of var or std (backward_op) with respect to x.
Tensor moment_backward(detail::OpId backward_op, const Tensor& grad_output, const Tensor& x,
                       int axis, bool keepdim, std::int64_t correction, Execution execution) {
    const std::string name = detail::op_name(backward_op);
    Shape out_shape;
    const int normalized_axis = moment_axis(name, x, axis, keepdim, correction, out_shape);
    if (!grad_output.defined()) {
        throw std::invalid_argument(name + ": undefined grad_output");
    }
    if (grad_output.shape() != out_shape) {
        throw std::invalid_argument(name + ": grad_output has shape " +
                                    to_string(grad_output.shape()) + ", expected " +
                                    to_string(out_shape));
    }
    if (grad_output.dtype() != x.dtype() || grad_output.device() != x.device()) {
        throw std::invalid_argument(name + ": grad_output and x differ in dtype or device");
    }
    Tensor out = Tensor::empty(x.shape(), x.dtype(), x.device());
    detail::dispatch(backward_op,
                     moment_args({x.contiguous(), grad_output.contiguous()}, out,
                                 normalized_axis, correction),
                     execution);
    return out;
}

// var or std (op) along one axis, recording autograd through `backward`.
template <typename Backward>
Tensor moment(detail::OpId op, const Tensor& x, int axis, bool keepdim, std::int64_t correction,
              Execution execution, Backward backward) {
    Shape out_shape;
    const int normalized_axis =
        moment_axis(detail::op_name(op), x, axis, keepdim, correction, out_shape);
    Tensor out = Tensor::empty(out_shape, x.dtype(), x.device());
    detail::dispatch(op, moment_args({x.contiguous()}, out, normalized_axis, correction),
                     execution);
    if (x.requires_grad()) {
        detail::AutogradAccess::record(
            out, {x}, [x, axis, keepdim, correction, execution, backward](const Tensor& gradient) {
                detail::autograd::NoGradGuard guard;
                detail::autograd::propagate(
                    x, backward(gradient, x, axis, keepdim, correction, execution));
            });
    }
    return out;
}

} // namespace

Tensor var(const Tensor& x, int axis, bool keepdim, std::int64_t correction, Execution execution) {
    return moment(detail::OpId::Var, x, axis, keepdim, correction, execution, var_backward);
}

Tensor var_backward(const Tensor& grad_output, const Tensor& x, int axis, bool keepdim,
                    std::int64_t correction, Execution execution) {
    return moment_backward(detail::OpId::VarBackward, grad_output, x, axis, keepdim, correction,
                           execution);
}

Tensor std(const Tensor& x, int axis, bool keepdim, std::int64_t correction, Execution execution) {
    return moment(detail::OpId::Std, x, axis, keepdim, correction, execution, std_backward);
}

Tensor std_backward(const Tensor& grad_output, const Tensor& x, int axis, bool keepdim,
                    std::int64_t correction, Execution execution) {
    return moment_backward(detail::OpId::StdBackward, grad_output, x, axis, keepdim, correction,
                           execution);
}

// ---- sum_of_squares, any, all, logsumexp, cumsum, norm, normalize --------------------------

namespace {

// A validated axis reduction: the input packed and the output shape.
struct AxisCall {
    Tensor input; // contiguous
    int axis = 0;
    Shape out_shape;
};

AxisCall axis_call(const std::string& name, const Tensor& x, int axis, bool keepdim,
                   std::vector<DType> dtypes = {DType::F32}) {
    if (!x.defined()) {
        throw std::invalid_argument(name + ": undefined tensor");
    }
    bool dtype_ok = false;
    for (DType d : dtypes) {
        dtype_ok = dtype_ok || x.dtype() == d;
    }
    if (!dtype_ok) {
        throw std::invalid_argument(name + ": unsupported dtype " + dtype_name(x.dtype()));
    }
    if (x.dim() == 0) {
        throw std::invalid_argument(name + ": input must have at least one dimension");
    }
    AxisCall call;
    call.axis = axis < 0 ? axis + x.dim() : axis;
    if (call.axis < 0 || call.axis >= x.dim()) {
        throw std::invalid_argument(name + ": axis " + std::to_string(axis) +
                                    " out of range for " + std::to_string(x.dim()) +
                                    " dimensions");
    }
    call.out_shape = x.shape();
    if (keepdim) {
        call.out_shape[static_cast<std::size_t>(call.axis)] = 1;
    } else {
        call.out_shape.erase(call.out_shape.begin() + call.axis);
    }
    call.input = x.contiguous();
    return call;
}

// The whole tensor as one axis: x flattened to [numel], reduced to a scalar.
AxisCall whole_call(const std::string& name, const Tensor& x,
                    std::vector<DType> dtypes = {DType::F32}) {
    if (!x.defined()) {
        throw std::invalid_argument(name + ": undefined tensor");
    }
    AxisCall call = axis_call(name, x.contiguous().view({x.numel()}), 0, false, std::move(dtypes));
    call.out_shape = {};
    return call;
}

detail::OpArgs axis_args(std::vector<Tensor> inputs, std::vector<Tensor> outputs, int axis) {
    detail::OpArgs args{std::move(inputs), std::move(outputs)};
    args.axis = axis;
    return args;
}

// A gradient of the reduced shape, made contiguous and given x's rank (a size-1 axis), as the
// backward kernels read it: the [outer, inner] layout does not depend on keepdim.
Tensor reduced_gradient(const std::string& name, const Tensor& grad_output, const Tensor& x,
                        const AxisCall& call) {
    if (!grad_output.defined()) {
        throw std::invalid_argument(name + ": undefined grad_output");
    }
    if (grad_output.shape() != call.out_shape) {
        throw std::invalid_argument(name + ": grad_output has shape " +
                                    to_string(grad_output.shape()) + ", expected " +
                                    to_string(call.out_shape));
    }
    if (grad_output.dtype() != x.dtype() || grad_output.device() != x.device()) {
        throw std::invalid_argument(name + ": grad_output and x differ in dtype or device");
    }
    return grad_output.contiguous();
}

Tensor sum_of_squares_impl(const Tensor& x, AxisCall call, bool whole, int axis, bool keepdim,
                           Execution execution) {
    Tensor out = Tensor::empty(call.out_shape, x.dtype(), x.device());
    detail::dispatch(detail::OpId::SumOfSquares, axis_args({call.input}, {out}, call.axis),
                     execution);
    if (x.requires_grad()) {
        detail::AutogradAccess::record(
            out, {x}, [x, whole, axis, keepdim, execution](const Tensor& gradient) {
                detail::autograd::NoGradGuard guard;
                // 2 * x * grad, the gradient broadcast back along the reduced axis.
                Tensor g = gradient.contiguous();
                if (whole) {
                    g = g.view({});
                } else if (!keepdim) {
                    g = g.unsqueeze(axis < 0 ? axis + x.dim() : axis);
                }
                const Tensor two = Tensor::full({}, 2.0, x.dtype(), x.device());
                detail::autograd::propagate(x, mul(mul(x, g, execution), two, execution));
            });
    }
    return out;
}

Tensor truth(detail::OpId op, const AxisCall& call, Execution execution) {
    Tensor out = Tensor::empty(call.out_shape, DType::Bool, call.input.device());
    detail::dispatch(op, axis_args({call.input}, {out}, call.axis), execution);
    return out;
}

void require_order(const std::string& name, double p) {
    if (!(p > 0.0)) {
        throw std::invalid_argument(name + ": p must be positive, got " + std::to_string(p));
    }
}

} // namespace

Tensor sum_of_squares(const Tensor& x, Execution execution) {
    return sum_of_squares_impl(x, whole_call("sum_of_squares", x), true, 0, false, execution);
}

Tensor sum_of_squares(const Tensor& x, int axis, bool keepdim, Execution execution) {
    return sum_of_squares_impl(x, axis_call("sum_of_squares", x, axis, keepdim), false, axis,
                               keepdim, execution);
}

Tensor any(const Tensor& x, Execution execution) {
    return truth(detail::OpId::Any, whole_call("any", x, {DType::F32, DType::Bool}), execution);
}

Tensor any(const Tensor& x, int axis, bool keepdim, Execution execution) {
    return truth(detail::OpId::Any, axis_call("any", x, axis, keepdim, {DType::F32, DType::Bool}),
                 execution);
}

Tensor all(const Tensor& x, Execution execution) {
    return truth(detail::OpId::All, whole_call("all", x, {DType::F32, DType::Bool}), execution);
}

Tensor all(const Tensor& x, int axis, bool keepdim, Execution execution) {
    return truth(detail::OpId::All, axis_call("all", x, axis, keepdim, {DType::F32, DType::Bool}),
                 execution);
}

Tensor logsumexp(const Tensor& x, int axis, bool keepdim, Execution execution) {
    const AxisCall call = axis_call("logsumexp", x, axis, keepdim);
    Tensor out = Tensor::empty(call.out_shape, x.dtype(), x.device());
    detail::dispatch(detail::OpId::LogSumExp, axis_args({call.input}, {out}, call.axis),
                     execution);
    if (x.requires_grad()) {
        detail::AutogradAccess::record(
            out, {x}, [x, axis, keepdim, execution](const Tensor& gradient) {
                detail::autograd::NoGradGuard guard;
                detail::autograd::propagate(
                    x, logsumexp_backward(gradient, x, axis, keepdim, execution));
            });
    }
    return out;
}

Tensor logsumexp_backward(const Tensor& grad_output, const Tensor& x, int axis, bool keepdim,
                          Execution execution) {
    const std::string name = "logsumexp_backward";
    const AxisCall call = axis_call(name, x, axis, keepdim);
    const Tensor g = reduced_gradient(name, grad_output, x, call);
    Tensor lse = Tensor::empty(call.out_shape, x.dtype(), x.device());
    detail::dispatch(detail::OpId::LogSumExp, axis_args({call.input}, {lse}, call.axis),
                     execution);
    Tensor out = Tensor::empty(x.shape(), x.dtype(), x.device());
    detail::dispatch(detail::OpId::LogSumExpBackward,
                     axis_args({call.input, lse, g}, {out}, call.axis), execution);
    return out;
}

Tensor cumsum(const Tensor& x, int axis, bool reverse, Execution execution) {
    const AxisCall call = axis_call("cumsum", x, axis, true);
    Tensor out = Tensor::empty(x.shape(), x.dtype(), x.device());
    detail::OpArgs args = axis_args({call.input}, {out}, call.axis);
    args.reverse = reverse;
    detail::dispatch(detail::OpId::Cumsum, args, execution);
    if (x.requires_grad()) {
        detail::AutogradAccess::record(
            out, {x}, [x, axis, reverse, execution](const Tensor& gradient) {
                detail::autograd::NoGradGuard guard;
                detail::autograd::propagate(x, cumsum(gradient, axis, !reverse, execution));
            });
    }
    return out;
}

namespace {

Tensor norm_impl(const Tensor& x, const AxisCall& call, double p, bool whole, int axis,
                 bool keepdim, Execution execution) {
    require_order("norm", p);
    Tensor out = Tensor::empty(call.out_shape, x.dtype(), x.device());
    detail::OpArgs args = axis_args({call.input}, {out}, call.axis);
    args.order = p;
    detail::dispatch(detail::OpId::Norm, args, execution);
    if (x.requires_grad()) {
        detail::AutogradAccess::record(
            out, {x}, [x, p, whole, axis, keepdim, execution](const Tensor& gradient) {
                detail::autograd::NoGradGuard guard;
                if (whole) {
                    const Tensor flat = x.contiguous().view({x.numel()});
                    detail::autograd::propagate(
                        x, norm_backward(gradient, flat, p, 0, false, execution).view(x.shape()));
                } else {
                    detail::autograd::propagate(
                        x, norm_backward(gradient, x, p, axis, keepdim, execution));
                }
            });
    }
    return out;
}

} // namespace

Tensor norm(const Tensor& x, double p, Execution execution) {
    return norm_impl(x, whole_call("norm", x), p, true, 0, false, execution);
}

Tensor norm(const Tensor& x, double p, int axis, bool keepdim, Execution execution) {
    return norm_impl(x, axis_call("norm", x, axis, keepdim), p, false, axis, keepdim, execution);
}

Tensor norm_backward(const Tensor& grad_output, const Tensor& x, double p, int axis, bool keepdim,
                     Execution execution) {
    const std::string name = "norm_backward";
    require_order(name, p);
    const AxisCall call = axis_call(name, x, axis, keepdim);
    const Tensor g = reduced_gradient(name, grad_output, x, call);
    Tensor value = Tensor::empty(call.out_shape, x.dtype(), x.device());
    detail::OpArgs forward = axis_args({call.input}, {value}, call.axis);
    forward.order = p;
    detail::dispatch(detail::OpId::Norm, forward, execution);
    Tensor out = Tensor::empty(x.shape(), x.dtype(), x.device());
    detail::OpArgs args = axis_args({call.input, value, g}, {out}, call.axis);
    args.order = p;
    detail::dispatch(detail::OpId::NormBackward, args, execution);
    return out;
}

namespace {

detail::OpArgs normalize_args(std::vector<Tensor> inputs, Tensor out, int axis, double p,
                              double eps) {
    detail::OpArgs args = axis_args(std::move(inputs), {std::move(out)}, axis);
    args.order = p;
    args.epsilon = static_cast<float>(eps);
    return args;
}

void require_eps(const std::string& name, double eps) {
    if (!(eps >= 0.0)) {
        throw std::invalid_argument(name + ": eps must be non-negative");
    }
}

} // namespace

Tensor normalize(const Tensor& x, double p, int axis, double eps, Execution execution) {
    const std::string name = "normalize";
    require_order(name, p);
    require_eps(name, eps);
    const AxisCall call = axis_call(name, x, axis, true);
    Tensor out = Tensor::empty(x.shape(), x.dtype(), x.device());
    detail::dispatch(detail::OpId::Normalize, normalize_args({call.input}, out, call.axis, p, eps),
                     execution);
    if (x.requires_grad()) {
        detail::AutogradAccess::record(out, {x}, [x, p, axis, eps, execution](const Tensor& gradient) {
            detail::autograd::NoGradGuard guard;
            detail::autograd::propagate(x, normalize_backward(gradient, x, p, axis, eps, execution));
        });
    }
    return out;
}

Tensor normalize_backward(const Tensor& grad_output, const Tensor& x, double p, int axis,
                          double eps, Execution execution) {
    const std::string name = "normalize_backward";
    require_order(name, p);
    require_eps(name, eps);
    const AxisCall call = axis_call(name, x, axis, true);
    if (!grad_output.defined() || grad_output.shape() != x.shape()) {
        throw std::invalid_argument(name + ": grad_output must have x's shape " +
                                    to_string(x.shape()));
    }
    Tensor out = Tensor::empty(x.shape(), x.dtype(), x.device());
    detail::dispatch(detail::OpId::NormalizeBackward,
                     normalize_args({call.input, grad_output.contiguous()}, out, call.axis, p, eps),
                     execution);
    return out;
}

} // namespace mensurflow
