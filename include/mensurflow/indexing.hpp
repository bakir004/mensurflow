// Creating, picking and placing elements by index. The controllers are src/ops/indexing/.
//
// Index tensors are i32 or i64; a negative index counts from the end of its axis, and one out of range
// throws std::invalid_argument. Results are new tensors (x is never changed). Every op runs on every device.
// On a GPU the indices are checked by the kernel, which cannot throw: the error comes when values next
// return to the host (to_vector, item, synchronize), naming the op. masked_select, nonzero, unique and
// segment_sum read a count back from the GPU, since their result's size depends on the values.
#pragma once

#include <mensurflow/device.hpp>
#include <mensurflow/kernel.hpp>
#include <mensurflow/tensor.hpp>

#include <cstdint>
#include <limits>
#include <vector>

namespace mensurflow {

// start, start + step, ... before end (step may be negative, not 0), made on `device`.
Tensor arange(double start, double end, double step = 1, DType dtype = DType::f32, Device device = cpu());
Tensor arange(double end, DType dtype = DType::f32, Device device = cpu());

// indices [...] -> [..., classes] of 0 and 1 (i64), a 1 at each index.
Tensor one_hot(const Tensor& indices, int64_t classes, Kernel how = {});
// The rows of weight [V, D] at indices [...]: [..., D].
Tensor embedding(const Tensor& weight, const Tensor& indices, Kernel how = {});
// 1 at the largest element along axis (the first of equal ones), 0 elsewhere; x's shape and dtype.
Tensor hardmax(const Tensor& x, int axis = -1, Kernel how = {});

// x with out[i][index[i][j][k]][k] = src[i][j][k] along axis 1 (torch.scatter); index has x's rank and is no
// larger than src. Where indices repeat, the CPU keeps the last write; a GPU keeps one of them (as PyTorch).
Tensor scatter(const Tensor& x, int axis, const Tensor& index, const Tensor& src, Kernel how = {});
Tensor scatter(const Tensor& x, int axis, const Tensor& index, float value, Kernel how = {});
// The same, combining every value sent to one element (and x's own unless include_self is false).
enum class ScatterReduction { sum, prod, mean, amax, amin };
Tensor scatter_reduce(const Tensor& x, int axis, const Tensor& index, const Tensor& src, ScatterReduction reduce,
                      bool include_self = true, Kernel how = {});

// x[indices[0][i], indices[1][i], ...] = values[i] (or += when accumulate): the index tensors broadcast to
// one shape S and pick the first indices.size() axes; values broadcast to S + the remaining axes.
Tensor index_put(const Tensor& x, const std::vector<Tensor>& indices, const Tensor& values, bool accumulate = false,
                 Kernel how = {});

// x with src written over a slice, an index, or the diagonal (as slice, select, diagonal in movement.hpp).
Tensor slice_scatter(const Tensor& x, const Tensor& src, int axis = 0, int64_t start = 0,
                     int64_t end = std::numeric_limits<int64_t>::max(), int64_t step = 1, Kernel how = {});
Tensor select_scatter(const Tensor& x, const Tensor& src, int axis, int64_t index, Kernel how = {});
Tensor diagonal_scatter(const Tensor& x, const Tensor& src, int64_t offset = 0, int axis0 = 0, int axis1 = 1,
                        Kernel how = {});

// The elements where mask (bool, broadcasting to x) is true, in order, as a vector.
Tensor masked_select(const Tensor& x, const Tensor& mask, Kernel how = {});
// x with its elements where mask is true replaced by consecutive elements of source.
Tensor masked_scatter(const Tensor& x, const Tensor& mask, const Tensor& source, Kernel how = {});
// The indices of the nonzero elements, [count, rank] (i64), in row-major order.
Tensor nonzero(const Tensor& x, Kernel how = {});

// indices [..., k] picks x[b..., i0, ..., ik-1] (with the first batch_dims axes of x and indices shared):
// the result is indices.shape[:-1] + x.shape[batch_dims + k:] (TensorFlow's gather_nd).
Tensor gather_nd(const Tensor& x, const Tensor& indices, int batch_dims = 0, Kernel how = {});
// The inverse: x with the slices at indices [..., k] set to (or, accumulating, increased by) updates.
Tensor scatter_nd(const Tensor& x, const Tensor& indices, const Tensor& updates, bool accumulate = false, Kernel how = {});
// The same into zeros of `shape`, adding repeated indices (TensorFlow's scatter_nd).
Tensor scatter_nd(const Tensor& indices, const Tensor& updates, const Shape& shape, Kernel how = {});

// The distinct values of x (flattened), sorted; inverse maps each element of x to its value (x's shape), and
// counts says how often each value occurs (both i64).
struct UniqueResult {
    Tensor values, inverse, counts;
};
UniqueResult unique(const Tensor& x, Kernel how = {});

} // namespace mensurflow
