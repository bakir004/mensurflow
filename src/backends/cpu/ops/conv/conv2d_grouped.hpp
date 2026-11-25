// CPU 2-D convolution with dilation and groups, float32 NCHW. The plain case (dilation 1, groups
// 1) keeps the tuned kernels in conv2d.hpp; these cover everything else, and the op layer also
// lowers conv1d and conv_transpose2d onto them.
//
// Groups split the channels: input channels [g * C_in/G, (g + 1) * C_in/G) feed output channels
// [g * C_out/G, (g + 1) * C_out/G), and the weight is [C_out, C_in/G, kH, kW]. Dilation spreads the
// kernel taps: tap (i, j) reads input row oh * stride_h - pad_h + i * dilation_h (and likewise for
// columns), so H_out = floor((H + 2 pad_h - dilation_h (kH - 1) - 1) / stride_h) + 1.
//
// Three paths:
// * depthwise (C_in/G == 1, each output channel reads one input channel: MobileNet's 3x3 layers):
//   no im2col. The input plane is copied into a zero-padded buffer split into stride_h x stride_w
//   phase planes, so every tap reads one contiguous run. The forward pass sums the taps of 8
//   outputs in a register and stores them once; the weight gradient keeps one accumulator per tap
//   (up to 64 taps) while reading the gradient once; the data gradient is the forward pass's
//   adjoint (tap * gradient added into a zeroed phase buffer, read back out; stride 1 uses the
//   flipped-tap correlation instead).
// * small groups (at most 16 output channels per group, AVX2): a direct kernel on the group's phase
//   planes, 4 output channels x 16 positions in registers per (input channel, tap) step; the weight
//   gradient as blocked dot products over the valid columns.
// * otherwise: the forward pass in tasks of (image, group, tile of output pixels), each building
//   the tile's dilated im2col block and running the single-threaded packed GEMM into the tile's
//   output columns. The data gradient with stride 1 is the forward pass of the gradient with the
//   flipped, transposed weight (same tiles); other strides compute weight_g^T * grad_y_g per
//   (image, group) and a dilated col2im. The weight gradient sums per-image GEMMs in image order.
//
// Vector reads that run past the end of a row only ever feed outputs that are dropped, or are
// masked off: an inf in the input reaches exactly the gradients of the taps that read it.
//
// The parallel versions split those tasks, planes or channels across threads (or, for the col2im
// path with fewer (image, group) pairs than threads, run the GEMM on all threads); every output is
// computed with the same operations in the same order as in the sequential version, so they give
// exactly the sequential bits at every thread count. AVX2 is chosen at run time, the same way in
// both. Callers (src/ops) have validated the shapes; buffers are contiguous.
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
