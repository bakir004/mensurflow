// CPU segment reductions: data[rows, inner] reduced by a segment id per row into
// out[segments, inner]. segment_sum (sorted ids) and the unsorted_segment_* ops share these
// kernels; the op layer checks the ids (0 <= id < segments, and non-decreasing for the sorted op).
//
// Conventions (TensorFlow's): an empty segment gives 0 for sum, 1 for prod, the lowest float
// (-FLT_MAX) for max and the largest (FLT_MAX) for min. A NaN in a segment makes its max and min
// NaN. Sums and products accumulate in double, rows in increasing order.
//
// The parallel versions first group the rows by segment (a stable counting sort of the ids), then
// reduce each (segment, chunk of up to 256 columns) in increasing row order on one thread, which is
// exactly the order of the sequential loop, so they give the sequential bits at every thread count.
// With few outputs and many rows (segment_splits_rows) they instead cut the rows into fixed blocks
// of about 2^15 elements, reduce each block into its own accumulators and merge the blocks in
// order: max and min are still exact, sum and prod can differ from the sequential result in the
// last bits but are the same at every thread count.
#pragma once

#include <cstdint>

namespace mensurflow::cpu {

enum class SegmentOp : int { Sum = 0, Max = 1, Min = 2, Prod = 3 };

struct SegmentShape {
    std::int64_t rows = 0, inner = 0, segments = 0;
};

// Whether the parallel forward pass uses fixed blocks of rows (fewer than 64 (segment, column
// chunk) items, at most 4096 outputs, at least four blocks of rows). A function of the shape only.
bool segment_splits_rows(const SegmentShape& s);

void segment_reduce_f32_sequential(const float* data, const std::int64_t* ids, float* out,
                                   const SegmentShape& s, SegmentOp op);
void segment_reduce_f32_parallel(const float* data, const std::int64_t* ids, float* out,
                                 const SegmentShape& s, SegmentOp op);

// grad_data[rows, inner] from grad[segments, inner] and the forward output:
//   sum:      grad[id]
//   max, min: grad[id] / k on the k elements of the segment equal to its result (NaN counts as
//             equal to a NaN result), 0 elsewhere (TensorFlow's rule)
//   prod:     grad[id] * the product of the segment's other elements (computed without dividing,
//             so zeros are handled)
// Overwrites grad_data. Every element of grad_data is computed the same way in both versions, so
// the parallel one is exact. The sum's gradient is a gather, one row per task; max and min with few
// outputs count the ties in blocks of rows (integers) and then write rows; otherwise, and always
// for prod, the rows are grouped by segment.
void segment_reduce_backward_f32_sequential(const float* data, const std::int64_t* ids,
                                            const float* out, const float* grad, float* grad_data,
                                            const SegmentShape& s, SegmentOp op);
void segment_reduce_backward_f32_parallel(const float* data, const std::int64_t* ids,
                                          const float* out, const float* grad, float* grad_data,
                                          const SegmentShape& s, SegmentOp op);

} // namespace mensurflow::cpu
