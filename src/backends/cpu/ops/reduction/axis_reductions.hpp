// CPU kernels for the reductions and scans added in the plan of 2026-11-20: sum_of_squares, any,
// all, logsumexp, cumsum, norm and normalize along one axis, each with a sequential version (the
// correctness baseline) and a parallel one built on parallel_for (src/backends/cpu/parallel.hpp).
//
// A contiguous row-major tensor reduced along one axis is seen as x[outer, width, inner]: `width`
// is the size of the axis, `outer` the product of the sizes before it, `inner` the product of the
// sizes after it. A whole-tensor reduction is outer = inner = 1. Outputs have [outer, inner]
// elements (cumsum and the backward passes have x's shape).
//
// Callers (src/ops) have validated the shapes, so kernels do no checking of their own.
//
// Determinism: the work is a list of items, an item being one line o and a chunk of up to 256
// neighbouring positions i. The parallel versions split the work by shape only, never by thread
// count, so each gives the same bits at every thread count. Where every item is computed by one
// thread (splits_axis false) they give exactly the sequential bits; with few items and a long axis
// each item is cut into fixed blocks of rows (about reduction_block elements) whose partial results
// are combined in order, which can differ from the sequential result in the last bits.
#pragma once

#include <algorithm>
#include <cstdint>

namespace mensurflow::cpu {

struct AxisDims {
    std::int64_t outer = 1, width = 0, inner = 1;
};

// Elements per block when a long axis is split across threads.
constexpr std::int64_t reduction_block = std::int64_t{1} << 15;
// The axis is split into blocks when there are fewer items than this (see above) ...
constexpr std::int64_t reduction_min_items = 32;

// ... and the axis holds at least two blocks. A function of the shape only.
inline bool splits_axis(const AxisDims& d) {
    const std::int64_t chunk = std::min<std::int64_t>(d.inner, 256);
    const std::int64_t items = d.outer * ((d.inner + 255) / 256);
    const std::int64_t rows = std::max<std::int64_t>(1, reduction_block / std::max<std::int64_t>(chunk, 1));
    return items < reduction_min_items && d.width >= 2 * rows;
}

// out[o, i] = sum over r of x[o, r, i]^2, accumulated in double. An empty axis gives 0.
void sum_of_squares_f32_sequential(const float* x, float* out, AxisDims d);
void sum_of_squares_f32_parallel(const float* x, float* out, AxisDims d);

// any: out = 1 if some x[o, r, i] is nonzero (NaN counts as nonzero), else 0; an empty axis gives
// 0. all: out = 1 if every element is nonzero; an empty axis gives 1. x is float32 or a byte mask
// (Bool, any nonzero byte is true); out is a byte mask holding 0 or 1. Exact at every thread
// count.
void any_f32_sequential(const float* x, std::uint8_t* out, AxisDims d);
void any_f32_parallel(const float* x, std::uint8_t* out, AxisDims d);
void all_f32_sequential(const float* x, std::uint8_t* out, AxisDims d);
void all_f32_parallel(const float* x, std::uint8_t* out, AxisDims d);
void any_u8_sequential(const std::uint8_t* x, std::uint8_t* out, AxisDims d);
void any_u8_parallel(const std::uint8_t* x, std::uint8_t* out, AxisDims d);
void all_u8_sequential(const std::uint8_t* x, std::uint8_t* out, AxisDims d);
void all_u8_parallel(const std::uint8_t* x, std::uint8_t* out, AxisDims d);

// out = log(sum over r of exp(x[o, r, i])), computed stably as m + log(sum exp(x - m)) with m the
// running maximum (the sum kept in double and rescaled when the maximum grows). An empty axis gives
// -inf; all -inf gives -inf; any +inf gives +inf; any NaN gives NaN.
void logsumexp_f32_sequential(const float* x, float* out, AxisDims d);
void logsumexp_f32_parallel(const float* x, float* out, AxisDims d);

// grad_x[o, r, i] = grad[o, i] * exp(x[o, r, i] - lse[o, i]) (the softmax), with lse the forward
// result. Where lse is -inf (an empty or all -inf line) the gradient is 0.
void logsumexp_backward_f32_sequential(const float* x, const float* lse, const float* grad,
                                       float* grad_x, AxisDims d);
void logsumexp_backward_f32_parallel(const float* x, const float* lse, const float* grad,
                                     float* grad_x, AxisDims d);

// Inclusive prefix sums along the axis, accumulated in double: out[o, r, i] = sum over r' <= r of
// x[o, r', i]. reverse = true gives suffix sums (sum over r' >= r), which is cumsum's backward.
// out has x's shape and must not overlap x.
void cumsum_f32_sequential(const float* x, float* out, AxisDims d, bool reverse);
void cumsum_f32_parallel(const float* x, float* out, AxisDims d, bool reverse);

// The p-norm along the axis: out = (sum |x|^p)^(1/p) for 0 < p < inf (in double; p = 1 and p = 2
// have their own loops), out = max |x| for p = inf. An empty axis gives 0. A NaN gives NaN; an
// infinity gives +inf (unless there is also a NaN).
void norm_f32_sequential(const float* x, float* out, AxisDims d, double p);
void norm_f32_parallel(const float* x, float* out, AxisDims d, double p);

// grad_x = grad * d norm / d x, with `norm` the forward result:
//   p = 1:        grad * sign(x)                      (0 at x = 0)
//   1 < p < inf:  grad * sign(x) |x|^(p-1) / norm^(p-1) (0 where norm = 0)
//   p = inf:      grad * sign(x) / k on the k elements with |x| = norm, 0 elsewhere (as PyTorch)
//   0 < p < 1:    as 1 < p < inf, 0 where x = 0.
void norm_backward_f32_sequential(const float* x, const float* norm, const float* grad,
                                  float* grad_x, AxisDims d, double p);
void norm_backward_f32_parallel(const float* x, const float* norm, const float* grad,
                                float* grad_x, AxisDims d, double p);

// y = x / max(norm_p(x), eps) along the axis (PyTorch's F.normalize). y has x's shape.
void normalize_f32_sequential(const float* x, float* y, AxisDims d, double p, double eps);
void normalize_f32_parallel(const float* x, float* y, AxisDims d, double p, double eps);

// The gradient of normalize: with n = norm_p(x) and s = max(n, eps),
//   n > eps:  grad_x = grad / s - (sum over the line of grad * x) / s^2 * d n / d x
//   n <= eps: grad_x = grad / eps
// where d n / d x is the norm's derivative above.
void normalize_backward_f32_sequential(const float* x, const float* grad, float* grad_x,
                                       AxisDims d, double p, double eps);
void normalize_backward_f32_parallel(const float* x, const float* grad, float* grad_x, AxisDims d,
                                     double p, double eps);

} // namespace mensurflow::cpu
