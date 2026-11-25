// Segment reductions: rows of `data` combined by an integer segment id per row (TensorFlow's
// segment_sum and unsorted_segment_*). The last argument says where the op runs (see
// execution.hpp). Only float32 data with I64 ids, and only CPU kernels so far.
//
// data is [rows, ...] and segment_ids is [rows] (I64); the result is [segments, ...], row k
// combining every data row whose id is k. Conventions (TensorFlow's):
// * An empty segment gives 0 for sum, 1 for prod, the lowest float (-FLT_MAX) for max and the
//   largest (FLT_MAX) for min.
// * A NaN in a segment makes its max and min NaN (and propagates through sum and prod).
// * Sums and products accumulate in double, rows in increasing order, so the result is the same at
//   every thread count (the parallel kernel groups rows by segment and keeps that order).
// * Ids outside [0, segments) are rejected with invalid_argument (TensorFlow drops negative ids
//   in the unsorted ops; here they are an error).
// Every op records autograd for data: sum passes the gradient of each segment to its rows; max and
// min share it equally among the rows that reach the result; prod multiplies it by the product of
// the segment's other rows.
#pragma once

#include "mensurflow/execution.hpp"
#include "mensurflow/tensor.hpp"

#include <cstdint>

namespace mensurflow {

// Sorted ids (non-decreasing, else invalid_argument); segments = the last id + 1 (0 rows give 0
// segments).
Tensor segment_sum(const Tensor& data, const Tensor& segment_ids,
                   Execution execution = Execution::Auto);

// Ids in any order; num_segments >= 0 sets the number of result rows.
Tensor unsorted_segment_sum(const Tensor& data, const Tensor& segment_ids,
                            std::int64_t num_segments, Execution execution = Execution::Auto);
Tensor unsorted_segment_max(const Tensor& data, const Tensor& segment_ids,
                            std::int64_t num_segments, Execution execution = Execution::Auto);
Tensor unsorted_segment_min(const Tensor& data, const Tensor& segment_ids,
                            std::int64_t num_segments, Execution execution = Execution::Auto);
Tensor unsorted_segment_prod(const Tensor& data, const Tensor& segment_ids,
                             std::int64_t num_segments, Execution execution = Execution::Auto);

} // namespace mensurflow
