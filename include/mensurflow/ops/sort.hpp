// Sorting along one axis. The last argument says where the op runs (see execution.hpp); the result
// is on the input's device. Only float32 input, and only CPU kernels so far.
//
// Order and ties (as PyTorch's stable sort): ascending puts NaN after every number, descending
// puts NaN first; -0 and +0 compare equal. The sort is stable in both directions, so equal values
// (and NaNs) keep their input order and the result is unique: the same values and indices at every
// thread count. Values keep their bits (a -0 stays -0).
#pragma once

#include "mensurflow/execution.hpp"
#include "mensurflow/tensor.hpp"

namespace mensurflow {

struct SortResult {
    Tensor values;  // F32, x's shape
    Tensor indices; // I64, x's shape: the input position along the axis of each value
};

// Sorts x along `axis` (default the last; negative counts from the end). Records autograd for x
// through the values (the gradient is scattered back through the indices; see sort_backward).
// A scalar or an axis of more than 2^32 - 1 elements is rejected.
SortResult sort(const Tensor& x, int axis = -1, bool descending = false,
                Execution execution = Execution::Auto);

// Only the indices of sort(x, axis, descending). Not differentiable.
Tensor argsort(const Tensor& x, int axis = -1, bool descending = false,
               Execution execution = Execution::Auto);

// The gradient of sort's values with respect to x: grad_x[..., indices[..., r, ...], ...] =
// grad_output[..., r, ...] along the axis. indices must be I64 with grad_output's shape and hold a
// permutation of 0 .. size - 1 on every line (as sort returns).
Tensor sort_backward(const Tensor& grad_output, const Tensor& indices, int axis = -1,
                     Execution execution = Execution::Auto);

} // namespace mensurflow
