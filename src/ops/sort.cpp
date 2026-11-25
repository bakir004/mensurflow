// Validation and dispatch for sort, argsort and sort_backward; conventions in
// include/mensurflow/ops/sort.hpp.
#include "mensurflow/ops/sort.hpp"

#include "core/autograd.hpp"
#include "core/dispatcher.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace mensurflow {

namespace {

int sort_axis(const std::string& name, const Tensor& x, int axis) {
    if (!x.defined()) {
        throw std::invalid_argument(name + ": undefined tensor");
    }
    if (x.dtype() != DType::F32) {
        throw std::invalid_argument(name + ": only float32 is supported, got " +
                                    dtype_name(x.dtype()));
    }
    if (x.dim() == 0) {
        throw std::invalid_argument(name + ": input must have at least one dimension");
    }
    const int normalized = axis < 0 ? axis + x.dim() : axis;
    if (normalized < 0 || normalized >= x.dim()) {
        throw std::invalid_argument(name + ": axis " + std::to_string(axis) +
                                    " out of range for " + std::to_string(x.dim()) +
                                    " dimensions");
    }
    if (x.size(normalized) > std::int64_t{0xffffffff}) {
        throw std::invalid_argument(name + ": axes longer than 2^32 - 1 are not supported");
    }
    return normalized;
}

SortResult sort_impl(const std::string& name, const Tensor& x, int axis, bool descending,
                     Execution execution) {
    const int normalized = sort_axis(name, x, axis);
    SortResult result{Tensor::empty(x.shape(), DType::F32, x.device()),
                      Tensor::empty(x.shape(), DType::I64, x.device())};
    detail::OpArgs args{{x.contiguous()}, {result.values, result.indices}};
    args.axis = normalized;
    args.descending = descending;
    detail::dispatch(detail::OpId::Sort, args, execution);
    return result;
}

} // namespace

SortResult sort(const Tensor& x, int axis, bool descending, Execution execution) {
    SortResult result = sort_impl("sort", x, axis, descending, execution);
    if (x.requires_grad()) {
        // A private copy of the indices, so changing the returned ones does not change the gradient.
        Tensor saved = Tensor::empty(x.shape(), DType::I64, x.device());
        saved.copy_from(result.indices);
        detail::AutogradAccess::record(
            result.values, {x}, [x, saved, axis, execution](const Tensor& gradient) {
                detail::autograd::NoGradGuard guard;
                detail::autograd::propagate(x, sort_backward(gradient, saved, axis, execution));
            });
    }
    return result;
}

Tensor argsort(const Tensor& x, int axis, bool descending, Execution execution) {
    return sort_impl("argsort", x, axis, descending, execution).indices;
}

Tensor sort_backward(const Tensor& grad_output, const Tensor& indices, int axis,
                     Execution execution) {
    const std::string name = "sort_backward";
    const int normalized = sort_axis(name, grad_output, axis);
    if (!indices.defined() || indices.dtype() != DType::I64 ||
        indices.shape() != grad_output.shape()) {
        throw std::invalid_argument(name + ": indices must be I64 with grad_output's shape " +
                                    to_string(grad_output.shape()));
    }
    if (indices.device() != grad_output.device()) {
        throw std::invalid_argument(name + ": indices and grad_output are on different devices");
    }
    Tensor out = Tensor::empty(grad_output.shape(), DType::F32, grad_output.device());
    detail::OpArgs args{{grad_output.contiguous(), indices.contiguous()}, {out}};
    args.axis = normalized;
    detail::dispatch(detail::OpId::SortBackward, args, execution);
    return out;
}

} // namespace mensurflow
