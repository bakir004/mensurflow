// Convolution and pooling over images. The last argument says where the op runs (see
// execution.hpp); the result is on the inputs' device. Only float32, and only CPU kernels so far.
//
// Layout and conventions for conv2d (pooling's are further down):
// * NCHW: input x[N, C_in, H, W], weight[C_out, C_in, kH, kW], optional bias[C_out], output
//   y[N, C_out, H_out, W_out]. Inputs may be views; they are packed before the kernel runs.
// * Separate stride {stride_h, stride_w} >= 1 and zero padding {pad_h, pad_w} >= 0 per dimension.
//   Padding is added on both sides and reads as zero.
// * H_out = floor((H + 2 * pad_h - kH) / stride_h) + 1 and W_out likewise. A kernel larger than the
//   padded input (an output size below 1) is rejected, as is a kernel dimension of 0.
// * Dilation {dilation_h, dilation_w} >= 1 spreads the kernel taps: tap (i, j) reads input row
//   oh * stride_h - pad_h + i * dilation_h, and H_out = floor((H + 2 pad_h - dilation_h (kH - 1)
//   - 1) / stride_h) + 1. groups >= 1 must divide C_in and C_out; the weight is then
//   [C_out, C_in / groups, kH, kW] and output channels [g * C_out/G, (g + 1) * C_out/G) read only
//   input channels [g * C_in/G, (g + 1) * C_in/G). groups == C_in is a depthwise convolution
//   (MobileNet), which has its own direct kernel.
// * y[n, co, oh, ow] = bias[co] + sum over ci, i, j of
//   weight[co, ci, i, j] * x[n, g * C_in/G + ci, oh * stride_h - pad_h + i * dilation_h,
//                            ow * stride_w - pad_w + j * dilation_w].
//   This is cross-correlation, as in PyTorch and every other framework (the kernel is not flipped).
// * Computed as im2col + the packed GEMM, one image (and group) at a time; dilation 1 and groups 1
//   use the tuned kernels with three parallel strategies. Products accumulate in float32, so
//   results can differ from a direct loop in the last bits.
// * Empty batch or C_out == 0 gives an empty output; C_in == 0 gives the bias (or zeros).
#pragma once

#include "mensurflow/execution.hpp"
#include "mensurflow/tensor.hpp"

#include <array>
#include <cstdint>

namespace mensurflow {

// A pair of sizes for the two spatial dimensions, in the order {height, width}.
using Size2d = std::array<std::int64_t, 2>;

// 2-D convolution (see the conventions above). bias may be nullptr. Records autograd when x,
// weight or bias requires gradients; the backward pass uses the three functions below, and the
// weight and bias gradients sum over the batch.
Tensor conv2d(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr,
              Size2d stride = {1, 1}, Size2d padding = {0, 0}, Size2d dilation = {1, 1},
              std::int64_t groups = 1, Execution execution = Execution::Auto);

// The gradient of conv2d with respect to its input x of shape input_shape [N, C_in, H, W], given
// the gradient of its output grad_output [N, C_out, H_out, W_out] and the weight. Computed as
// weight^T * grad_output per image, then col2im (overlapping windows add up).
Tensor conv2d_backward_data(const Tensor& grad_output, const Tensor& weight,
                            const Shape& input_shape, Size2d stride = {1, 1},
                            Size2d padding = {0, 0}, Execution execution = Execution::Auto);

// The gradient of conv2d with respect to a weight of shape weight_shape [C_out, C_in, kH, kW],
// given grad_output and the forward input x. Summed over the batch; an empty batch gives zeros.
Tensor conv2d_backward_weight(const Tensor& grad_output, const Tensor& x,
                              const Shape& weight_shape, Size2d stride = {1, 1},
                              Size2d padding = {0, 0}, Execution execution = Execution::Auto);

// The gradient of conv2d with respect to its bias: grad_output [N, C_out, H_out, W_out] summed over
// N, H_out and W_out (in double), giving [C_out].
Tensor conv2d_backward_bias(const Tensor& grad_output, Execution execution = Execution::Auto);

// The data and weight gradients of a convolution with dilation and groups (dilation {1, 1} and
// groups 1 are the functions above). Per (image, group): weight_g^T * grad_output_g and the dilated
// col2im; the weight gradient sums the images in order.
Tensor conv2d_backward_data(const Tensor& grad_output, const Tensor& weight,
                            const Shape& input_shape, Size2d stride, Size2d padding,
                            Size2d dilation, std::int64_t groups,
                            Execution execution = Execution::Auto);
Tensor conv2d_backward_weight(const Tensor& grad_output, const Tensor& x,
                              const Shape& weight_shape, Size2d stride, Size2d padding,
                              Size2d dilation, std::int64_t groups,
                              Execution execution = Execution::Auto);

// 1-D convolution: x [N, C_in, L], weight [C_out, C_in / groups, K], optional bias [C_out], output
// [N, C_out, L_out] with L_out = floor((L + 2 padding - dilation (K - 1) - 1) / stride) + 1. The
// same conventions as conv2d; computed as conv2d on [N, C_in, 1, L] (views, so autograd works).
Tensor conv1d(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr,
              std::int64_t stride = 1, std::int64_t padding = 0, std::int64_t dilation = 1,
              std::int64_t groups = 1, Execution execution = Execution::Auto);

// Transposed 2-D convolution (the adjoint of conv2d, "deconvolution"): x [N, C_in, H, W], weight
// [C_in, C_out / groups, kH, kW] (PyTorch's layout), optional bias [C_out], output [N, C_out,
// H_out, W_out] with H_out = (H - 1) stride_h - 2 pad_h + dilation_h (kH - 1) + output_padding_h + 1.
// output_padding must be smaller than the stride (PyTorch also allows it below the dilation; that
// case is rejected here). Computed as conv2d_backward_data of the convolution that maps the output
// shape to x's shape. Records autograd for x (a conv2d of the gradient), weight and bias.
Tensor conv_transpose2d(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr,
                        Size2d stride = {1, 1}, Size2d padding = {0, 0},
                        Size2d output_padding = {0, 0}, Size2d dilation = {1, 1},
                        std::int64_t groups = 1, Execution execution = Execution::Auto);

// Transposed 1D convolution: x [N,C_in,L], weight [C_in,C_out/groups,K].
// L_out = (L-1)*stride - 2*padding + dilation*(K-1) + output_padding + 1.
// 0 <= output_padding < stride; lowers to conv_transpose2d, including autograd.
Tensor conv_transpose1d(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr,
                        std::int64_t stride = 1, std::int64_t padding = 0,
                        std::int64_t output_padding = 0, std::int64_t dilation = 1,
                        std::int64_t groups = 1, Execution execution = Execution::Auto);

// ---- Pooling -------------------------------------------------------------------------------
//
// Conventions shared by max_pool2d and avg_pool2d:
// * NCHW input x[N, C, H, W] with H, W >= 1; each channel is pooled on its own; output
//   [N, C, H_out, W_out]. Inputs may be views.
// * kernel_size {kH, kW}, each at least 1. stride {stride_h, stride_w}, each at least 1, or
//   {0, 0} (the default) for stride = kernel_size. Zero padding {pad_h, pad_w} with
//   0 <= pad <= kernel / 2 in each dimension (PyTorch's rule), so every window holds at least one
//   input cell.
// * H_out = floor((H + 2 * pad_h - kH) / stride_h) + 1 and W_out likewise (ceil_mode = false). An
//   output size below 1 is rejected. Dilation is always 1.

struct MaxPool2dResult {
    Tensor output;  // F32 [N, C, H_out, W_out]
    Tensor indices; // I64 [N, C, H_out, W_out]
};

// Max pooling. indices holds, for every output element, the position ih * W + iw of the chosen
// cell within its own [H, W] plane (as PyTorch). Padded cells are never chosen. Ties go to the
// first cell of the window in row-major order. NaN follows argmax and max: a NaN beats every
// number, the first NaN of the window is chosen and the output is NaN. Records autograd for x
// with a private copy of the indices (changing the returned indices does not change the
// gradient); the backward pass is max_pool2d_backward.
MaxPool2dResult max_pool2d(const Tensor& x, Size2d kernel_size, Size2d stride = {0, 0},
                           Size2d padding = {0, 0}, Execution execution = Execution::Auto);

// The gradient of max_pool2d with respect to an input of shape input_shape [N, C, H, W]: every
// element of grad_output is added to the input cell its index names (a cell chosen by several
// overlapping windows gets the sum); all other cells are 0. indices must be I64 with
// grad_output's shape and values in [0, H * W).
Tensor max_pool2d_backward(const Tensor& grad_output, const Tensor& indices,
                           const Shape& input_shape, Execution execution = Execution::Auto);

// Average pooling: the sum of each window's input cells divided by kH * kW. Padded cells count in
// the divisor as zeros (PyTorch's default count_include_pad = true), so a window that overlaps the
// padding averages to less than the mean of its input cells. ceil_mode is false, so no window
// reaches past the padding and the divisor is always kH * kW. The window sum is accumulated in
// double. Records autograd for x; the backward pass is avg_pool2d_backward.
Tensor avg_pool2d(const Tensor& x, Size2d kernel_size, Size2d stride = {0, 0},
                  Size2d padding = {0, 0}, Execution execution = Execution::Auto);

// The gradient of avg_pool2d with respect to an input of shape input_shape [N, C, H, W]: each
// element of grad_output divided by kH * kW and added to every input cell of its window
// (overlapping windows add up). Pass the same kernel_size, stride and padding as the forward call.
Tensor avg_pool2d_backward(const Tensor& grad_output, const Shape& input_shape,
                           Size2d kernel_size, Size2d stride = {0, 0}, Size2d padding = {0, 0},
                           Execution execution = Execution::Auto);

// ---- Adaptive and global pooling -----------------------------------------------------------

// Average pooling to a fixed output size [N, C, out_h, out_w] (PyTorch's adaptive_avg_pool2d):
// output row oh averages input rows [floor(oh H / out_h), ceil((oh + 1) H / out_h)) and likewise
// for columns, so bins overlap when H is not a multiple of out_h. Sums in double. Records autograd
// for x; the backward pass is adaptive_avg_pool2d_backward.
Tensor adaptive_avg_pool2d(const Tensor& x, Size2d output_size,
                           Execution execution = Execution::Auto);
Tensor adaptive_avg_pool2d_backward(const Tensor& grad_output, const Shape& input_shape,
                                    Execution execution = Execution::Auto);

// The mean of every [H, W] plane: adaptive_avg_pool2d(x, {1, 1}), shape [N, C, 1, 1] (the
// classifier head of ResNet and most CNNs).
Tensor global_avg_pool2d(const Tensor& x, Execution execution = Execution::Auto);

// The largest cell of every [H, W] plane, [N, C, 1, 1], with max_pool2d's rules (ties to the first
// cell, the first NaN wins) and its index ih * W + iw. Records autograd for x with a private copy
// of the indices.
MaxPool2dResult global_max_pool2d(const Tensor& x, Execution execution = Execution::Auto);
Tensor global_max_pool2d_backward(const Tensor& grad_output, const Tensor& indices,
                                  const Shape& input_shape, Execution execution = Execution::Auto);

// ---- Upsampling ----------------------------------------------------------------------------
//
// To a given output size {out_h, out_w} (any size, so also down), or by a scale factor (the output
// size is floor(H * scale) and the index rules use H / out_h, PyTorch's recompute_scale_factor).

// PyTorch's mode="nearest": output row oh reads input row min(floor(oh * H / out_h), H - 1)
// (float scale), columns alike. Records autograd for x.
Tensor upsample_nearest2d(const Tensor& x, Size2d output_size,
                          Execution execution = Execution::Auto);
Tensor upsample_nearest2d(const Tensor& x, double scale_factor,
                          Execution execution = Execution::Auto);
// Every input cell gets the sum of the gradients of the outputs that read it (in double).
Tensor upsample_nearest2d_backward(const Tensor& grad_output, const Shape& input_shape,
                                   Execution execution = Execution::Auto);

// Bilinear interpolation, PyTorch's rules: with align_corners = false the source row is
// (oh + 0.5) H / out_h - 0.5 clamped at 0; with true it is oh (H - 1) / (out_h - 1). Computed in
// float. Records autograd for x.
Tensor upsample_bilinear2d(const Tensor& x, Size2d output_size, bool align_corners = false,
                           Execution execution = Execution::Auto);
Tensor upsample_bilinear2d(const Tensor& x, double scale_factor, bool align_corners = false,
                           Execution execution = Execution::Auto);
Tensor upsample_bilinear2d_backward(const Tensor& grad_output, const Shape& input_shape,
                                    bool align_corners = false,
                                    Execution execution = Execution::Auto);

} // namespace mensurflow
