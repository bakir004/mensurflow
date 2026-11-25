// CPU 2-D convolution with dilation and groups, float32 NCHW. The plain case (dilation 1, groups
// 1) keeps the tuned kernels in conv2d.hpp; these cover everything else, and the op layer also
// lowers conv1d and conv_transpose2d onto them.
//
// Groups split the channels: input channels [g * C_in/G, (g + 1) * C_in/G) feed output channels
// [g * C_out/G, (g + 1) * C_out/G), and the weight is [C_out, C_in/G, kH, kW]. Dilation spreads the
// kernel taps: tap (i, j) reads input row oh * stride_h - pad_h + i * dilation_h (and likewise for
// columns), so H_out = floor((H + 2 pad_h - dilation_h (kH - 1) - 1) / stride_h) + 1.
//
// Two paths:
// * depthwise (C_in/G == 1, each output channel reads one input channel: MobileNet's 3x3 layers):
//   a direct loop per plane, tap by tap over whole output rows, no im2col;
// * otherwise, per (image, group): a dilated im2col of the group's channels and the packed GEMM.
//
// The parallel versions split (image, group) pairs or planes across threads, or, when there are
// fewer of those than threads, run the GEMM itself on all threads; every output is computed with
// the same operations in the same order, so they give exactly the sequential bits at every thread
// count. Callers (src/ops) have validated the shapes; buffers are contiguous.
#pragma once

#include <cstdint>

namespace mensurflow::cpu {

struct GroupedConvShape {
    std::int64_t n = 0, c_in = 0, h = 0, w = 0;
    std::int64_t c_out = 0, kh = 0, kw = 0;
    std::int64_t stride_h = 1, stride_w = 1, pad_h = 0, pad_w = 0;
    std::int64_t dilation_h = 1, dilation_w = 1, groups = 1;
    std::int64_t h_out = 0, w_out = 0;
};

// True when the depthwise path is taken: one input channel per group.
inline bool is_depthwise(const GroupedConvShape& s) { return s.groups == s.c_in && s.c_in > 0; }

// y = conv2d(x, weight, dilation, groups) + bias (bias may be nullptr).
void conv2d_grouped_f32_sequential(const float* x, const float* weight, const float* bias,
                                   float* y, const GroupedConvShape& s);
void conv2d_grouped_f32_parallel(const float* x, const float* weight, const float* bias, float* y,
                                 const GroupedConvShape& s);

// grad_x [n, c_in, h, w] from grad_y: per (image, group), cols = weight_g^T * grad_y_g, then the
// dilated col2im (depthwise: a direct scatter per input plane). Overwrites grad_x.
void conv2d_grouped_backward_data_f32_sequential(const float* grad_y, const float* weight,
                                                 float* grad_x, const GroupedConvShape& s);
void conv2d_grouped_backward_data_f32_parallel(const float* grad_y, const float* weight,
                                               float* grad_x, const GroupedConvShape& s);

// grad_weight [c_out, c_in / groups, kh, kw], summed over the batch in image order (depthwise: in
// double, per output channel). Overwrites grad_weight.
void conv2d_grouped_backward_weight_f32_sequential(const float* grad_y, const float* x,
                                                   float* grad_weight, const GroupedConvShape& s);
void conv2d_grouped_backward_weight_f32_parallel(const float* grad_y, const float* x,
                                                 float* grad_weight, const GroupedConvShape& s);

} // namespace mensurflow::cpu
