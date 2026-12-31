// Convolutions, pooling and upsampling on NCHW tensors (f32). The controllers are src/ops/conv/.
//
// A convolution is im2col and one gemm: the input's patches are one strided view, packed by a copy, and
// multiplied with the weights by the device's gemm (cuBLAS, MPS, our Vulkan kernel, the CPU's). Pooling is a
// reduction over the same view. So all of these run on every device, except max_pool2d_with_indices and the
// upsampling of sizes that are not whole multiples (CPU).
#pragma once

#include <mensurflow/blas/gemm.hpp>
#include <mensurflow/kernel.hpp>
#include <mensurflow/tensor.hpp>

#include <cstdint>

namespace mensurflow {

struct Size2d {
    int64_t h = 1, w = 1;
};

// x [N, C, H, W] with weight [O, C / groups, kh, kw] and bias [O]: [N, O, Ho, Wo] where
// Ho = (H + 2 padding.h - dilation.h (kh - 1) - 1) / stride.h + 1.
Tensor conv2d(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr, Size2d stride = {1, 1},
              Size2d padding = {0, 0}, Size2d dilation = {1, 1}, int64_t groups = 1, GemmKernel how = {});
Tensor conv1d(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr, int64_t stride = 1, int64_t padding = 0,
              int64_t dilation = 1, int64_t groups = 1, GemmKernel how = {}); // x [N, C, L], weight [O, C / groups, k]

// The transposed convolution (the gradient of conv2d with respect to its input): weight [C, O / groups, kh, kw],
// Ho = (H - 1) stride.h - 2 padding.h + dilation.h (kh - 1) + output_padding.h + 1.
Tensor conv_transpose2d(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr, Size2d stride = {1, 1},
                        Size2d padding = {0, 0}, Size2d output_padding = {0, 0}, Size2d dilation = {1, 1},
                        int64_t groups = 1, GemmKernel how = {});
Tensor conv_transpose1d(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr, int64_t stride = 1,
                        int64_t padding = 0, int64_t output_padding = 0, int64_t dilation = 1, int64_t groups = 1,
                        GemmKernel how = {});

// Pooling over kernel windows; stride {0, 0} means the kernel size. Padding is at most half the kernel.
// max_pool2d pads with -infinity; avg_pool2d with zeros, which count in the average unless
// count_include_pad is false.
Tensor max_pool2d(const Tensor& x, Size2d kernel, Size2d stride = {0, 0}, Size2d padding = {0, 0}, Kernel how = {});
struct MaxPool2dResult {
    Tensor output;  // [N, C, Ho, Wo]
    Tensor indices; // i64, the position ih * W + iw in x of each maximum (the first of equal ones)
};
MaxPool2dResult max_pool2d_with_indices(const Tensor& x, Size2d kernel, Size2d stride = {0, 0}, Size2d padding = {0, 0},
                                        Kernel how = {}); // CPU
Tensor avg_pool2d(const Tensor& x, Size2d kernel, Size2d stride = {0, 0}, Size2d padding = {0, 0},
                  bool count_include_pad = true, Kernel how = {});
// The output cell (i, j) averages rows floor(i H / Ho) to ceil((i + 1) H / Ho) and the same for columns.
Tensor adaptive_avg_pool2d(const Tensor& x, Size2d output_size, Kernel how = {});
Tensor global_avg_pool2d(const Tensor& x, Kernel how = {}); // [N, C, 1, 1]
Tensor global_max_pool2d(const Tensor& x, Kernel how = {});

// Nearest: output (i, j) copies input (floor(i H / Ho), floor(j W / Wo)); on every device when the sizes are
// whole multiples, else on the CPU. Bilinear (CPU): half-pixel centers, or the corners aligned.
Tensor upsample_nearest2d(const Tensor& x, Size2d output_size, Kernel how = {});
Tensor upsample_bilinear2d(const Tensor& x, Size2d output_size, bool align_corners = false, Kernel how = {});

} // namespace mensurflow
