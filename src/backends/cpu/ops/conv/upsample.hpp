// CPU 2-D upsampling (any output size, so also downsampling), float32 NCHW, PyTorch's index rules:
//
// * nearest: output row oh reads input row min(floor(oh * scale), h - 1) with the float
//   scale = h / h_out (PyTorch's mode="nearest"; columns alike).
// * bilinear, align_corners = false: the source coordinate is (oh + 0.5) * h / h_out - 0.5,
//   clamped below at 0; align_corners = true: oh * (h - 1) / (h_out - 1) (0 when h_out = 1). The
//   two neighbouring rows h0 = floor(src) and min(h0 + 1, h - 1) get weights 1 - frac and frac;
//   columns alike. Computed in float, as PyTorch does for float tensors.
//
// Sequential versions are the baseline; the parallel versions split output rows (forward), input
// rows (nearest backward, a gather) or planes (bilinear backward, a scatter inside each plane) and
// give exactly the sequential bits at every thread count.
#pragma once

#include <cstdint>

namespace mensurflow::cpu {

struct UpsampleShape {
    std::int64_t n = 0, c = 0, h = 0, w = 0, h_out = 0, w_out = 0;
    bool align_corners = false; // bilinear only
};

void upsample_nearest2d_f32_sequential(const float* x, float* y, const UpsampleShape& s);
void upsample_nearest2d_f32_parallel(const float* x, float* y, const UpsampleShape& s);

// grad_x[ih, iw] = the sum (in double, in increasing output order) of grad_y over the outputs that
// read (ih, iw). Overwrites grad_x.
void upsample_nearest2d_backward_f32_sequential(const float* grad_y, float* grad_x,
                                                const UpsampleShape& s);
void upsample_nearest2d_backward_f32_parallel(const float* grad_y, float* grad_x,
                                              const UpsampleShape& s);

void upsample_bilinear2d_f32_sequential(const float* x, float* y, const UpsampleShape& s);
void upsample_bilinear2d_f32_parallel(const float* x, float* y, const UpsampleShape& s);

// Each grad_y element times its four weights added to its four input cells, outputs in row-major
// order (float accumulation, as PyTorch). Overwrites grad_x.
void upsample_bilinear2d_backward_f32_sequential(const float* grad_y, float* grad_x,
                                                 const UpsampleShape& s);
void upsample_bilinear2d_backward_f32_parallel(const float* grad_y, float* grad_x,
                                               const UpsampleShape& s);

} // namespace mensurflow::cpu
