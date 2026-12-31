// Sorting, binary search and segment reductions, on every device (on the GPUs a bitonic sort, stable like
// the CPU's). The controllers are src/ops/sort/.
#pragma once

#include <mensurflow/kernel.hpp>
#include <mensurflow/tensor.hpp>

namespace mensurflow {

// Sorted along axis (stable: equal values keep their order); NaN sorts as the largest value, as in
// PyTorch. indices (i64) says where each sorted value was.
struct SortResult {
    Tensor values, indices;
};
SortResult sort(const Tensor& x, int axis = -1, bool descending = false, Kernel how = {});
Tensor argsort(const Tensor& x, int axis = -1, bool descending = false, Kernel how = {});

// For each value, the index in an ascending sequence where it would be inserted: before equal elements, or
// after them when right (C++'s lower_bound and upper_bound). searchsorted takes a 1-d sequence for any values,
// or one sequence per row: [..., M] against values [..., K] with the same leading axes. bucketize takes 1-d
// boundaries. i64 results with the values' shape.
Tensor searchsorted(const Tensor& sorted_sequence, const Tensor& values, bool right = false, Kernel how = {});
Tensor bucketize(const Tensor& values, const Tensor& boundaries, bool right = false, Kernel how = {});

// Reductions of the rows of data [N, ...] by segment_ids [N] (i32 or i64, in [0, segments)): out[s] combines
// every row i with segment_ids[i] = s. segment_sum takes sorted ids and makes max id + 1 segments. Empty
// segments are 0 for sums, 1 for products, the lowest value for max and the highest for min (TensorFlow).
Tensor segment_sum(const Tensor& data, const Tensor& segment_ids, Kernel how = {});
Tensor unsorted_segment_sum(const Tensor& data, const Tensor& segment_ids, int64_t segments, Kernel how = {});
Tensor unsorted_segment_prod(const Tensor& data, const Tensor& segment_ids, int64_t segments, Kernel how = {});
Tensor unsorted_segment_max(const Tensor& data, const Tensor& segment_ids, int64_t segments, Kernel how = {});
Tensor unsorted_segment_min(const Tensor& data, const Tensor& segment_ids, int64_t segments, Kernel how = {});

} // namespace mensurflow
