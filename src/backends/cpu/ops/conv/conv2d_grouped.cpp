#include "backends/cpu/ops/conv/conv2d_grouped.hpp"

#include "backends/cpu/ops/gemm/gemm_packed.hpp"
#include "backends/cpu/parallel.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mensurflow::cpu {

namespace {

constexpr std::int64_t min_piece_work = std::int64_t{1} << 16;

std::int64_t ceil_div(std::int64_t a, std::int64_t b) {
    // b > 0; rounds toward +infinity for any sign of a.
    return a >= 0 ? (a + b - 1) / b : -((-a) / b);
}

// The output columns [lo, hi) whose tap j reads a column inside [0, w).
struct ColumnRange {
    std::int64_t lo, hi;
};

ColumnRange valid_columns(const GroupedConvShape& s, std::int64_t j) {
    const std::int64_t offset = j * s.dilation_w - s.pad_w; // iw = ow * stride_w + offset
    std::int64_t lo = ceil_div(-offset, s.stride_w);
    std::int64_t hi = s.w - 1 - offset < 0 ? 0 : (s.w - 1 - offset) / s.stride_w + 1;
    lo = std::max<std::int64_t>(lo, 0);
    hi = std::min(hi, s.w_out);
    return {lo, std::max(lo, hi)};
}

// ---- Depthwise -----------------------------------------------------------------------------

// Output planes [begin, end) of y, a plane being (image, output channel).
void depthwise_forward_planes(const float* x, const float* weight, const float* bias, float* y,
                              const GroupedConvShape& s, std::int64_t begin, std::int64_t end) {
    const std::int64_t multiplier = s.c_out / s.c_in;
    const std::int64_t plane_out = s.h_out * s.w_out;
    for (std::int64_t plane = begin; plane < end; ++plane) {
        const std::int64_t image = plane / s.c_out;
        const std::int64_t co = plane % s.c_out;
        const float* in = x + (image * s.c_in + co / multiplier) * s.h * s.w;
        const float* taps = weight + co * s.kh * s.kw;
        float* out = y + plane * plane_out;
        std::fill(out, out + plane_out, 0.0f);
        for (std::int64_t i = 0; i < s.kh; ++i) {
            for (std::int64_t j = 0; j < s.kw; ++j) {
                const float tap = taps[i * s.kw + j];
                const ColumnRange cols = valid_columns(s, j);
                for (std::int64_t oh = 0; oh < s.h_out; ++oh) {
                    const std::int64_t ih = oh * s.stride_h - s.pad_h + i * s.dilation_h;
                    if (ih < 0 || ih >= s.h) {
                        continue;
                    }
                    const float* row = in + ih * s.w + j * s.dilation_w - s.pad_w;
                    float* dst = out + oh * s.w_out;
                    if (s.stride_w == 1) {
                        for (std::int64_t ow = cols.lo; ow < cols.hi; ++ow) {
                            dst[ow] += tap * row[ow];
                        }
                    } else {
                        for (std::int64_t ow = cols.lo; ow < cols.hi; ++ow) {
                            dst[ow] += tap * row[ow * s.stride_w];
                        }
                    }
                }
            }
        }
        if (bias != nullptr) {
            const float b = bias[co];
            for (std::int64_t k = 0; k < plane_out; ++k) {
                out[k] += b;
            }
        }
    }
}

// Input planes [begin, end) of grad_x, a plane being (image, input channel).
void depthwise_backward_data_planes(const float* grad_y, const float* weight, float* grad_x,
                                    const GroupedConvShape& s, std::int64_t begin,
                                    std::int64_t end) {
    const std::int64_t multiplier = s.c_out / s.c_in;
    const std::int64_t plane_out = s.h_out * s.w_out;
    for (std::int64_t plane = begin; plane < end; ++plane) {
        const std::int64_t image = plane / s.c_in;
        const std::int64_t c = plane % s.c_in;
        float* dx = grad_x + plane * s.h * s.w;
        std::fill(dx, dx + s.h * s.w, 0.0f);
        for (std::int64_t co = c * multiplier; co < (c + 1) * multiplier; ++co) {
            const float* dy = grad_y + (image * s.c_out + co) * plane_out;
            const float* taps = weight + co * s.kh * s.kw;
            for (std::int64_t i = 0; i < s.kh; ++i) {
                for (std::int64_t j = 0; j < s.kw; ++j) {
                    const float tap = taps[i * s.kw + j];
                    const ColumnRange cols = valid_columns(s, j);
                    for (std::int64_t oh = 0; oh < s.h_out; ++oh) {
                        const std::int64_t ih = oh * s.stride_h - s.pad_h + i * s.dilation_h;
                        if (ih < 0 || ih >= s.h) {
                            continue;
                        }
                        float* row = dx + ih * s.w + j * s.dilation_w - s.pad_w;
                        const float* src = dy + oh * s.w_out;
                        for (std::int64_t ow = cols.lo; ow < cols.hi; ++ow) {
                            row[ow * s.stride_w] += tap * src[ow];
                        }
                    }
                }
            }
        }
    }
}

// Output channels [begin, end) of grad_weight [c_out, 1, kh, kw].
void depthwise_backward_weight_channels(const float* grad_y, const float* x, float* grad_weight,
                                        const GroupedConvShape& s, std::int64_t begin,
                                        std::int64_t end) {
    const std::int64_t multiplier = s.c_out / s.c_in;
    const std::int64_t plane_out = s.h_out * s.w_out;
    for (std::int64_t co = begin; co < end; ++co) {
        for (std::int64_t i = 0; i < s.kh; ++i) {
            for (std::int64_t j = 0; j < s.kw; ++j) {
                const ColumnRange cols = valid_columns(s, j);
                double total = 0.0;
                for (std::int64_t image = 0; image < s.n; ++image) {
                    const float* dy = grad_y + (image * s.c_out + co) * plane_out;
                    const float* in = x + (image * s.c_in + co / multiplier) * s.h * s.w;
                    for (std::int64_t oh = 0; oh < s.h_out; ++oh) {
                        const std::int64_t ih = oh * s.stride_h - s.pad_h + i * s.dilation_h;
                        if (ih < 0 || ih >= s.h) {
                            continue;
                        }
                        const float* row = in + ih * s.w + j * s.dilation_w - s.pad_w;
                        const float* src = dy + oh * s.w_out;
                        float partial = 0.0f; // one output row in float, rows added in double
                        for (std::int64_t ow = cols.lo; ow < cols.hi; ++ow) {
                            partial += src[ow] * row[ow * s.stride_w];
                        }
                        total += partial;
                    }
                }
                grad_weight[(co * s.kh + i) * s.kw + j] = static_cast<float>(total);
            }
        }
    }
}

// ---- im2col with dilation, for one group of one image --------------------------------------

// body(c) for c in [0, channels): on this thread, or (spread) one channel per task, which writes
// only its own rows of the column matrix (im2col) or its own plane (col2im), so the result is the
// same either way.
template <typename Body> void for_channels(std::int64_t channels, bool spread, Body&& body) {
    if (!spread) {
        for (std::int64_t c = 0; c < channels; ++c) {
            body(c);
        }
        return;
    }
    parallel_for(channels, 1, [&](std::int64_t b, std::int64_t e) {
        for (std::int64_t c = b; c < e; ++c) {
            body(c);
        }
    });
}

// image: the group's first channel, [cig, h, w]; cols [cig * kh * kw, h_out * w_out].
void im2col_dilated(const float* image, float* cols, const GroupedConvShape& s, std::int64_t cig,
                    bool spread) {
    const std::int64_t p = s.h_out * s.w_out;
    for_channels(cig, spread, [&](std::int64_t c) {
        for (std::int64_t i = 0; i < s.kh; ++i) {
            for (std::int64_t j = 0; j < s.kw; ++j) {
                float* dst = cols + ((c * s.kh + i) * s.kw + j) * p;
                const ColumnRange range = valid_columns(s, j);
                for (std::int64_t oh = 0; oh < s.h_out; ++oh) {
                    float* out = dst + oh * s.w_out;
                    const std::int64_t ih = oh * s.stride_h - s.pad_h + i * s.dilation_h;
                    if (ih < 0 || ih >= s.h) {
                        std::fill(out, out + s.w_out, 0.0f);
                        continue;
                    }
                    const float* row = image + (c * s.h + ih) * s.w + j * s.dilation_w - s.pad_w;
                    std::fill(out, out + range.lo, 0.0f);
                    for (std::int64_t ow = range.lo; ow < range.hi; ++ow) {
                        out[ow] = row[ow * s.stride_w];
                    }
                    std::fill(out + range.hi, out + s.w_out, 0.0f);
                }
            }
        }
    });
}

// The adjoint: adds cols back into image [cig, h, w] (which the caller zeroed).
void col2im_dilated(const float* cols, float* image, const GroupedConvShape& s, std::int64_t cig,
                    bool spread) {
    const std::int64_t p = s.h_out * s.w_out;
    for_channels(cig, spread, [&](std::int64_t c) {
        for (std::int64_t i = 0; i < s.kh; ++i) {
            for (std::int64_t j = 0; j < s.kw; ++j) {
                const float* src = cols + ((c * s.kh + i) * s.kw + j) * p;
                const ColumnRange range = valid_columns(s, j);
                for (std::int64_t oh = 0; oh < s.h_out; ++oh) {
                    const std::int64_t ih = oh * s.stride_h - s.pad_h + i * s.dilation_h;
                    if (ih < 0 || ih >= s.h) {
                        continue;
                    }
                    float* row = image + (c * s.h + ih) * s.w + j * s.dilation_w - s.pad_w;
                    const float* in = src + oh * s.w_out;
                    for (std::int64_t ow = range.lo; ow < range.hi; ++ow) {
                        row[ow * s.stride_w] += in[ow];
                    }
                }
            }
        }
    });
}

struct GroupSizes {
    std::int64_t cig, cog, k, p;
};

GroupSizes group_sizes(const GroupedConvShape& s) {
    const std::int64_t cig = s.c_in / s.groups;
    return {cig, s.c_out / s.groups, cig * s.kh * s.kw, s.h_out * s.w_out};
}

// One (image, group) pair of the forward pass. gemm is matmul_f32_packed or its parallel version.
template <typename Gemm>
void forward_item(const float* x, const float* weight, const float* bias, float* y,
                  const GroupedConvShape& s, std::int64_t item, std::vector<float>& cols,
                  Gemm gemm, bool spread) {
    const GroupSizes g = group_sizes(s);
    const std::int64_t image = item / s.groups;
    const std::int64_t group = item % s.groups;
    cols.resize(static_cast<std::size_t>(g.k * g.p));
    im2col_dilated(x + (image * s.c_in + group * g.cig) * s.h * s.w, cols.data(), s, g.cig, spread);
    float* out = y + (image * s.c_out + group * g.cog) * g.p;
    gemm(weight + group * g.cog * g.k, cols.data(), out, g.cog, g.p, g.k);
    if (bias != nullptr) {
        for (std::int64_t co = 0; co < g.cog; ++co) {
            const float b = bias[group * g.cog + co];
            float* row = out + co * g.p;
            for (std::int64_t q = 0; q < g.p; ++q) {
                row[q] += b;
            }
        }
    }
}

template <typename Gemm>
void backward_data_item(const float* grad_y, const float* weight, float* grad_x,
                        const GroupedConvShape& s, std::int64_t item, std::vector<float>& cols,
                        Gemm gemm, bool spread) {
    const GroupSizes g = group_sizes(s);
    const std::int64_t image = item / s.groups;
    const std::int64_t group = item % s.groups;
    cols.resize(static_cast<std::size_t>(g.k * g.p));
    // cols[k, p] = weight_g^T [k, cog] * grad_y_g [cog, p]; weight_g is [cog, k] row-major.
    gemm(weight + group * g.cog * g.k, 1, g.k, grad_y + (image * s.c_out + group * g.cog) * g.p,
         g.p, 1, cols.data(), g.p, g.k, g.p, g.cog);
    float* dx = grad_x + (image * s.c_in + group * g.cig) * s.h * s.w;
    std::fill(dx, dx + g.cig * s.h * s.w, 0.0f);
    col2im_dilated(cols.data(), dx, s, g.cig, spread);
}

// grad_weight of one group: the batch's products added in image order.
template <typename Gemm>
void backward_weight_group(const float* grad_y, const float* x, float* grad_weight,
                           const GroupedConvShape& s, std::int64_t group, Gemm gemm, bool spread) {
    const GroupSizes g = group_sizes(s);
    float* dw = grad_weight + group * g.cog * g.k;
    std::fill(dw, dw + g.cog * g.k, 0.0f);
    std::vector<float> cols(static_cast<std::size_t>(g.k * g.p));
    std::vector<float> product(static_cast<std::size_t>(g.cog * g.k));
    for (std::int64_t image = 0; image < s.n; ++image) {
        im2col_dilated(x + (image * s.c_in + group * g.cig) * s.h * s.w, cols.data(), s, g.cig, spread);
        // product[cog, k] = grad_y_g [cog, p] * cols^T [p, k].
        gemm(grad_y + (image * s.c_out + group * g.cog) * g.p, g.p, 1, cols.data(), 1, g.p,
             product.data(), g.k, g.cog, g.k, g.p);
        for (std::size_t q = 0; q < product.size(); ++q) {
            dw[q] += product[q];
        }
    }
}

void gemm_one(const float* a, const float* b, float* c, std::int64_t m, std::int64_t n,
              std::int64_t k) {
    matmul_f32_packed(a, b, c, m, n, k);
}
void gemm_all(const float* a, const float* b, float* c, std::int64_t m, std::int64_t n,
              std::int64_t k) {
    matmul_f32_packed_parallel(a, b, c, m, n, k);
}

// True when the pairs (or channels) alone keep every thread busy; otherwise the GEMM is split.
bool enough_items(std::int64_t items) { return items >= max_threads(); }

} // namespace

void conv2d_grouped_f32_sequential(const float* x, const float* weight, const float* bias,
                                   float* y, const GroupedConvShape& s) {
    if (is_depthwise(s)) {
        depthwise_forward_planes(x, weight, bias, y, s, 0, s.n * s.c_out);
        return;
    }
    std::vector<float> cols;
    for (std::int64_t item = 0; item < s.n * s.groups; ++item) {
        forward_item(x, weight, bias, y, s, item, cols, gemm_one, false);
    }
}

void conv2d_grouped_f32_parallel(const float* x, const float* weight, const float* bias, float* y,
                                 const GroupedConvShape& s) {
    if (is_depthwise(s)) {
        const std::int64_t cost = s.h_out * s.w_out * s.kh * s.kw;
        parallel_for(s.n * s.c_out, grain_for(min_piece_work, cost),
                     [&](std::int64_t b, std::int64_t e) {
                         depthwise_forward_planes(x, weight, bias, y, s, b, e);
                     });
        return;
    }
    const std::int64_t items = s.n * s.groups;
    if (enough_items(items)) {
        parallel_for(items, 1, [&](std::int64_t b, std::int64_t e) {
            std::vector<float> cols;
            for (std::int64_t item = b; item < e; ++item) {
                forward_item(x, weight, bias, y, s, item, cols, gemm_one, false);
            }
        });
        return;
    }
    std::vector<float> cols;
    for (std::int64_t item = 0; item < items; ++item) {
        forward_item(x, weight, bias, y, s, item, cols, gemm_all, true);
    }
}

void conv2d_grouped_backward_data_f32_sequential(const float* grad_y, const float* weight,
                                                 float* grad_x, const GroupedConvShape& s) {
    if (is_depthwise(s)) {
        depthwise_backward_data_planes(grad_y, weight, grad_x, s, 0, s.n * s.c_in);
        return;
    }
    std::vector<float> cols;
    for (std::int64_t item = 0; item < s.n * s.groups; ++item) {
        backward_data_item(grad_y, weight, grad_x, s, item, cols, matmul_f32_packed_strided, false);
    }
}

void conv2d_grouped_backward_data_f32_parallel(const float* grad_y, const float* weight,
                                               float* grad_x, const GroupedConvShape& s) {
    if (is_depthwise(s)) {
        const std::int64_t cost = (s.c_out / s.c_in) * s.h_out * s.w_out * s.kh * s.kw;
        parallel_for(s.n * s.c_in, grain_for(min_piece_work, cost),
                     [&](std::int64_t b, std::int64_t e) {
                         depthwise_backward_data_planes(grad_y, weight, grad_x, s, b, e);
                     });
        return;
    }
    const std::int64_t items = s.n * s.groups;
    if (enough_items(items)) {
        parallel_for(items, 1, [&](std::int64_t b, std::int64_t e) {
            std::vector<float> cols;
            for (std::int64_t item = b; item < e; ++item) {
                backward_data_item(grad_y, weight, grad_x, s, item, cols,
                                   matmul_f32_packed_strided, false);
            }
        });
        return;
    }
    std::vector<float> cols;
    for (std::int64_t item = 0; item < items; ++item) {
        backward_data_item(grad_y, weight, grad_x, s, item, cols,
                           matmul_f32_packed_parallel_strided, true);
    }
}

void conv2d_grouped_backward_weight_f32_sequential(const float* grad_y, const float* x,
                                                   float* grad_weight, const GroupedConvShape& s) {
    if (is_depthwise(s)) {
        depthwise_backward_weight_channels(grad_y, x, grad_weight, s, 0, s.c_out);
        return;
    }
    for (std::int64_t group = 0; group < s.groups; ++group) {
        backward_weight_group(grad_y, x, grad_weight, s, group, matmul_f32_packed_strided, false);
    }
}

void conv2d_grouped_backward_weight_f32_parallel(const float* grad_y, const float* x,
                                                 float* grad_weight, const GroupedConvShape& s) {
    if (is_depthwise(s)) {
        const std::int64_t cost = s.n * s.h_out * s.w_out * s.kh * s.kw;
        parallel_for(s.c_out, grain_for(min_piece_work, cost),
                     [&](std::int64_t b, std::int64_t e) {
                         depthwise_backward_weight_channels(grad_y, x, grad_weight, s, b, e);
                     });
        return;
    }
    if (enough_items(s.groups)) {
        parallel_for(s.groups, 1, [&](std::int64_t b, std::int64_t e) {
            for (std::int64_t group = b; group < e; ++group) {
                backward_weight_group(grad_y, x, grad_weight, s, group, matmul_f32_packed_strided, false);
            }
        });
        return;
    }
    for (std::int64_t group = 0; group < s.groups; ++group) {
        backward_weight_group(grad_y, x, grad_weight, s, group,
                              matmul_f32_packed_parallel_strided, true);
    }
}

} // namespace mensurflow::cpu
