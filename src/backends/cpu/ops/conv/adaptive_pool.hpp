// CPU adaptive and global pooling, float32 NCHW: adaptive_avg_pool2d (global_avg_pool2d is its
// 1 x 1 case) and global_max_pool2d. Each has a sequential version (the correctness baseline) and
// a parallel one; both compute every output with the same loop, so the parallel version gives
// exactly the sequential bits at every thread count.
//
// Callers (src/ops) have validated the shapes; buffers are contiguous.
#pragma once

#include <cstdint>

namespace mensurflow::cpu {

// Input x[n, c, h, w], output y[n, c, h_out, w_out]. Output row oh averages input rows
// [floor(oh * h / h_out), ceil((oh + 1) * h / h_out)), and likewise for columns (PyTorch's bins,
// which overlap when h is not a multiple of h_out). h, w, h_out, w_out >= 1.
struct AdaptivePoolShape {
    std::int64_t n = 0, c = 0, h = 0, w = 0, h_out = 1, w_out = 1;
};

// y = the mean of each bin, summed in double.
void adaptive_avg_pool2d_f32_sequential(const float* x, float* y, const AdaptivePoolShape& s);
// One task per output row (or per plane when h_out = 1).
void adaptive_avg_pool2d_f32_parallel(const float* x, float* y, const AdaptivePoolShape& s);

// grad_x[n, c, h, w]: every cell gets the sum, over the bins that contain it, of grad_y / (bin
// size), in double: per input row, the row bins' gradients scaled and summed per output column
// first, then the column bins per cell. Overwrites grad_x.
void adaptive_avg_pool2d_backward_f32_sequential(const float* grad_y, float* grad_x,
                                                 const AdaptivePoolShape& s);
// One task per input row.
void adaptive_avg_pool2d_backward_f32_parallel(const float* grad_y, float* grad_x,
                                               const AdaptivePoolShape& s);

// y[n, c] = the largest cell of each [h, w] plane; indices[n, c] its position ih * w + iw. Ties go
// to the first cell; a NaN beats every number and the first NaN is chosen (max_pool2d's rules).
void global_max_pool2d_f32_sequential(const float* x, float* y, std::int64_t* indices,
                                      const AdaptivePoolShape& s);
// One task per plane.
void global_max_pool2d_f32_parallel(const float* x, float* y, std::int64_t* indices,
                                    const AdaptivePoolShape& s);

// grad_x is zero except grad_x[n, c, indices[n, c]] = grad_y[n, c]. Overwrites grad_x.
void global_max_pool2d_backward_f32_sequential(const float* grad_y, const std::int64_t* indices,
                                               float* grad_x, const AdaptivePoolShape& s);
void global_max_pool2d_backward_f32_parallel(const float* grad_y, const std::int64_t* indices,
                                             float* grad_x, const AdaptivePoolShape& s);

} // namespace mensurflow::cpu
