// Reductions. The last argument says where the op runs (see execution.hpp); the result is on the
// inputs' device. F32 on CPU, plus full-tensor sum, mean, max and min and axis sum and mean on CUDA.
#pragma once

#include "mensurflow/execution.hpp"
#include "mensurflow/tensor.hpp"

namespace mensurflow {

// Returns the sum of all elements as a scalar tensor. An empty tensor sums to zero.
// NaN inputs propagate to the result.
Tensor sum(const Tensor& x, Execution execution = Execution::Auto);

// Returns the arithmetic mean of all elements as a scalar tensor. Empty tensors are invalid.
// NaN inputs propagate to the result.
Tensor mean(const Tensor& x, Execution execution = Execution::Auto);

// Returns the maximum element as a scalar tensor. Empty tensors are invalid. NaN inputs
// propagate to the result; positive zero wins when the maximum values are both zero.
Tensor max(const Tensor& x, Execution execution = Execution::Auto);
// Returns the minimum element as a scalar tensor. Empty tensors are invalid. NaN inputs propagate
// to the result.
Tensor min(const Tensor& x, Execution execution = Execution::Auto);
// Returns the product of all elements as a scalar tensor. An empty tensor gives one.
Tensor prod(const Tensor& x, Execution execution = Execution::Auto);

// Reduces one axis and optionally retains it as a size-one dimension. Empty reduction axes are
// invalid for mean and max; sum over an empty axis returns zeros.

// Sums along one axis: a [R, C] input reduced over axis 1 gives the [R] row sums.
Tensor sum(const Tensor& x, int axis, bool keepdim = false, Execution execution = Execution::Auto);
// Mean along one axis.
Tensor mean(const Tensor& x, int axis, bool keepdim = false, Execution execution = Execution::Auto);
// Largest value along one axis.
Tensor max(const Tensor& x, int axis, bool keepdim = false, Execution execution = Execution::Auto);
// Smallest value along one axis.
Tensor min(const Tensor& x, int axis, bool keepdim = false, Execution execution = Execution::Auto);
// Product along one axis.
Tensor prod(const Tensor& x, int axis, bool keepdim = false, Execution execution = Execution::Auto);

// Returns the index of the largest element independently along the last axis. Ties select the
// first index; a NaN selects its first index and propagates the NaN choice within that row.
// The result has the input shape with its last dimension removed and dtype int64. Empty axes are
// invalid. Only float32 input and CPU execution are supported so far.
Tensor argmax(const Tensor& x, int axis = -1, Execution execution = Execution::Auto);

// Returns the index of the smallest element independently along the last axis, with argmax's
// rules: only the last axis (axis -1 or dim - 1; others are invalid), ties select the first index,
// and a NaN counts as the extreme value, so the first NaN of a row is selected. The result has the
// input shape with its last dimension removed and dtype int64. Empty axes and scalars are invalid.
// Not differentiable. Only float32 input and CPU execution are supported so far.
Tensor argmin(const Tensor& x, int axis = -1, Execution execution = Execution::Auto);

// Variance along one axis (any axis; negative counts from the end), optionally keeping it as a
// size-one dimension:
//   var = sum((x - mean)^2) / (count - correction)
// with count the size of the axis. correction = 1 (the default, as in PyTorch) is the unbiased
// sample variance, correction = 0 the population variance; it must be >= 0. Computed in one pass
// with Welford's algorithm (mean and M2 in double), so a large mean with a small spread does not
// lose precision as sum(x^2) - count * mean^2 would.
// When count - correction <= 0 (for example one element with correction 1, or an empty axis) the
// result is NaN. A NaN or infinity among the reduced elements gives NaN. Records autograd for x;
// the backward pass is var_backward.
Tensor var(const Tensor& x, int axis, bool keepdim = false, std::int64_t correction = 1,
           Execution execution = Execution::Auto);

// The gradient of var(x, axis, keepdim, correction) with respect to x, given the gradient of its
// output (with var's output shape): grad * 2 * (x - mean) / (count - correction); NaN where
// count - correction <= 0.
Tensor var_backward(const Tensor& grad_output, const Tensor& x, int axis, bool keepdim = false,
                    std::int64_t correction = 1, Execution execution = Execution::Auto);

// Standard deviation along one axis: sqrt(var(x, axis, keepdim, correction)), with var's
// conventions (correction default 1, NaN when count - correction <= 0, Welford in double).
// Records autograd for x; the backward pass is std_backward.
Tensor std(const Tensor& x, int axis, bool keepdim = false, std::int64_t correction = 1,
           Execution execution = Execution::Auto);

// The gradient of std(x, axis, keepdim, correction) with respect to x:
// grad * (x - mean) / ((count - correction) * std). Where std is 0 (all elements equal) the
// gradient is 0, as in PyTorch, rather than 0 / 0; NaN where count - correction <= 0.
Tensor std_backward(const Tensor& grad_output, const Tensor& x, int axis, bool keepdim = false,
                    std::int64_t correction = 1, Execution execution = Execution::Auto);

// ---- sum_of_squares, any, all, logsumexp, cumsum, norm, normalize --------------------------
//
// Shared conventions: float32 input (any and all also take Bool), any axis (negative counts from
// the end), optional keepdim; views are packed first. The CPU kernels have a sequential and a
// parallel version; the parallel one gives the same bits at every thread count (exactly the
// sequential bits unless a long axis with fewer than 64 outputs is split into blocks).

// sum(x^2) over all elements (a scalar) or along one axis, accumulated in double. An empty input or
// axis gives 0. Records autograd for x (gradient 2 x grad).
Tensor sum_of_squares(const Tensor& x, Execution execution = Execution::Auto);
Tensor sum_of_squares(const Tensor& x, int axis, bool keepdim = false,
                      Execution execution = Execution::Auto);

// Whether any / every element is nonzero, over all elements (a scalar) or along one axis. The
// result is Bool (bytes 0 or 1). NaN counts as nonzero. An empty input or axis gives false for any
// and true for all. Float32 or Bool input; not differentiable.
Tensor any(const Tensor& x, Execution execution = Execution::Auto);
Tensor any(const Tensor& x, int axis, bool keepdim = false, Execution execution = Execution::Auto);
Tensor all(const Tensor& x, Execution execution = Execution::Auto);
Tensor all(const Tensor& x, int axis, bool keepdim = false, Execution execution = Execution::Auto);

// log(sum(exp(x))) along one axis, computed stably as m + log(sum(exp(x - m))) with the running
// maximum m (the sum in double). An empty axis or a line of -inf gives -inf; a +inf gives +inf; a
// NaN gives NaN. Records autograd for x; the backward pass is logsumexp_backward.
Tensor logsumexp(const Tensor& x, int axis, bool keepdim = false,
                 Execution execution = Execution::Auto);

// grad_output * softmax(x) along the axis (0 on lines whose logsumexp is -inf).
Tensor logsumexp_backward(const Tensor& grad_output, const Tensor& x, int axis,
                          bool keepdim = false, Execution execution = Execution::Auto);

// Inclusive prefix sums along one axis, accumulated in double: out[..., r, ...] = sum of
// x[..., r', ...] for r' <= r. reverse = true gives suffix sums (r' >= r). The result has x's
// shape. Records autograd for x (the gradient is cumsum of the gradient with reverse flipped).
Tensor cumsum(const Tensor& x, int axis, bool reverse = false,
              Execution execution = Execution::Auto);

// The p-norm, over all elements (a scalar) or along one axis: (sum |x|^p)^(1/p) for 0 < p < inf
// (in double), max |x| for p = inf (pass std::numeric_limits<double>::infinity()). p = 1 and p = 2
// are the L1 and L2 norms. An empty input gives 0; a NaN gives NaN. p must be positive. Records
// autograd for x; the backward pass is norm_backward (its subgradient at 0 is 0; for p = inf the
// gradient is shared equally among the elements that reach the maximum, as in PyTorch).
Tensor norm(const Tensor& x, double p = 2.0, Execution execution = Execution::Auto);
Tensor norm(const Tensor& x, double p, int axis, bool keepdim = false,
            Execution execution = Execution::Auto);
Tensor norm_backward(const Tensor& grad_output, const Tensor& x, double p, int axis,
                     bool keepdim = false, Execution execution = Execution::Auto);

// Lp normalization along one axis (PyTorch's F.normalize): x / max(norm_p(x, axis), eps), with
// the default p = 2, axis = 1 and eps = 1e-12. The result has x's shape. Records autograd for x;
// the backward pass is normalize_backward.
Tensor normalize(const Tensor& x, double p = 2.0, int axis = 1, double eps = 1e-12,
                 Execution execution = Execution::Auto);
Tensor normalize_backward(const Tensor& grad_output, const Tensor& x, double p = 2.0,
                          int axis = 1, double eps = 1e-12, Execution execution = Execution::Auto);

} // namespace mensurflow
