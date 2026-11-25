#include "backends/cpu/ops/conv/conv2d_grouped.hpp"

#include "backends/cpu/ops/gemm/gemm_packed.hpp"
#include "backends/cpu/ops/simd_exp.hpp"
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

// ---- Row helpers for the depthwise kernels (stride 1) ----------------------------------------
//
// AVX2 + FMA when the CPU has it, else plain loops. The sequential and parallel kernels make the same
// choice (depthwise_avx2()), and which elements of a row take the vector or the tail path depends
// only on the shape, so both give the same bits.

bool depthwise_avx2() { return simd::exp_avx2_available(); }

#ifdef MENSURFLOW_EXP_AVX2
// The first `count` (0..8) lanes set: the tail of a row is loaded and stored with a mask, so the
// whole row stays in vector code (masked-off lanes read as 0 and are not written).
MENSURFLOW_EXP_TARGET inline __m256i tail_mask(std::int64_t count) {
    alignas(32) static const std::int32_t table[16] = {-1, -1, -1, -1, -1, -1, -1, -1,
                                                       0,  0,  0,  0,  0,  0,  0,  0};
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(table + 8 - count));
}

MENSURFLOW_EXP_TARGET void row_axpy_avx2(float* dst, const float* src, float a, std::int64_t n) {
    const __m256 va = _mm256_set1_ps(a);
    std::int64_t k = 0;
    for (; k + 8 <= n; k += 8) {
        _mm256_storeu_ps(dst + k,
                         _mm256_fmadd_ps(va, _mm256_loadu_ps(src + k), _mm256_loadu_ps(dst + k)));
    }
    if (k < n) {
        const __m256i m = tail_mask(n - k);
        const __m256 v = _mm256_fmadd_ps(va, _mm256_maskload_ps(src + k, m),
                                         _mm256_maskload_ps(dst + k, m));
        _mm256_maskstore_ps(dst + k, m, v);
    }
}

MENSURFLOW_EXP_TARGET float row_dot_avx2(const float* a, const float* b, std::int64_t n) {
    __m256 acc = _mm256_setzero_ps();
    std::int64_t k = 0;
    for (; k + 8 <= n; k += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc);
    }
    if (k < n) {
        const __m256i m = tail_mask(n - k);
        acc = _mm256_fmadd_ps(_mm256_maskload_ps(a + k, m), _mm256_maskload_ps(b + k, m), acc);
    }
    alignas(32) float lane[8];
    _mm256_store_ps(lane, acc);
    return ((lane[0] + lane[1]) + (lane[2] + lane[3])) + ((lane[4] + lane[5]) + (lane[6] + lane[7]));
}
#endif

// dst[k] += a * src[k], k in [0, n).
void row_axpy(bool avx2, float* dst, const float* src, float a, std::int64_t n) {
#ifdef MENSURFLOW_EXP_AVX2
    if (avx2) {
        row_axpy_avx2(dst, src, a, n);
        return;
    }
#endif
    (void)avx2;
    for (std::int64_t k = 0; k < n; ++k) {
        dst[k] += a * src[k];
    }
}

// sum of a[k] * b[k], k in [0, n), in float.
float row_dot(bool avx2, const float* a, const float* b, std::int64_t n) {
#ifdef MENSURFLOW_EXP_AVX2
    if (avx2) {
        return row_dot_avx2(a, b, n);
    }
#endif
    (void)avx2;
    float sum = 0.0f;
    for (std::int64_t k = 0; k < n; ++k) {
        sum += a[k] * b[k];
    }
    return sum;
}

// ---- Depthwise -----------------------------------------------------------------------------

// ---- Depthwise with stride 1: whole "wide" planes ---------------------------------------------
//
// The input plane is copied once into a zero-padded buffer of row pitch wp = w + 2 pad_w. On that
// buffer, output (oh, ow) of tap (i, j) reads element (oh + i dil_h) * wp + ow + j dil_w, so one tap
// is one contiguous axpy over h_out * wp elements of a "wide" output with the same pitch, whose
// columns past w_out are junk and are dropped at the end. Short rows (14 x 14 planes) then cost one
// long vector loop per tap instead of 14 short ones. Every output still sums its taps in (i, j)
// order, the same in the sequential and the parallel kernel.

bool unit_stride(const GroupedConvShape& s) { return s.stride_h == 1 && s.stride_w == 1; }

// The plane [h, w] copied into pad[(r + pad_h) * wp + c + pad_w]; extra zeros after the last row
// cover the reads of the last taps' junk columns.
void pad_plane(const float* in, std::int64_t h, std::int64_t w, std::int64_t pad_h,
               std::int64_t pad_w, std::int64_t extra, std::vector<float>& pad) {
    const std::int64_t wp = w + 2 * pad_w;
    const std::int64_t hp = h + 2 * pad_h;
    pad.assign(static_cast<std::size_t>(hp * wp + extra), 0.0f);
    for (std::int64_t r = 0; r < h; ++r) {
        std::copy(in + r * w, in + (r + 1) * w, pad.data() + (r + pad_h) * wp + pad_w);
    }
}

// Any stride: the padded plane split into stride_h x stride_w phase planes, phase (a, b) holding
// padded cells (r * stride_h + a, c * stride_w + b) at (r, c) with row pitch wph. Output (oh, ow)
// of tap (i, j) reads padded cell (oh * stride_h + i dil_h, ow * stride_w + j dil_w), which is
// phase ((i dil_h) % stride_h, (j dil_w) % stride_w) at (oh + (i dil_h) / stride_h,
// ow + (j dil_w) / stride_w): again one contiguous run of h_out * wph elements per tap. With stride
// 1 there is one phase, the padded plane itself.
// Everything that depends only on the shape (sizes, tap offsets) is computed once per kernel call:
// on a 14 x 14 plane the 3 x 3 taps are a few hundred cycles of work, so even a few dozen integer
// divisions per plane are a visible cost.
struct Phases {
    const GroupedConvShape& s;
    std::vector<float> buf;
    std::vector<std::int64_t> offset; // per tap (i, j): where its run starts in buf
    std::int64_t hph = 0, wph = 0, size = 0, total = 0; // rows, pitch, floats of a phase, of buf

    explicit Phases(const GroupedConvShape& shape) : s(shape) {
        const std::int64_t hp = s.h + 2 * s.pad_h;
        const std::int64_t wp = s.w + 2 * s.pad_w;
        hph = (hp + s.stride_h - 1) / s.stride_h;
        wph = (wp + s.stride_w - 1) / s.stride_w;
        size = hph * wph;
        // The last taps' junk columns read up to (kw - 1) dil_w / stride_w past the last phase.
        total = s.stride_h * s.stride_w * size + (s.kw - 1) * s.dilation_w / s.stride_w + 1;
        for (std::int64_t i = 0; i < s.kh; ++i) {
            for (std::int64_t j = 0; j < s.kw; ++j) {
                const std::int64_t di = i * s.dilation_h, dj = j * s.dilation_w;
                offset.push_back(((di % s.stride_h) * s.stride_w + dj % s.stride_w) * size +
                                 (di / s.stride_h) * wph + dj / s.stride_w);
            }
        }
    }

    void build(const float* in) {
        buf.assign(static_cast<std::size_t>(total), 0.0f);
        // Padded row pr = r + pad_h is row pr / stride_h of row phase pr % stride_h; both are
        // stepped along instead of divided (a division per row is a visible cost on 14 x 14 planes).
        std::int64_t row_phase = s.pad_h % s.stride_h;
        std::int64_t phase_r = s.pad_h / s.stride_h;
        for (std::int64_t r = 0; r < s.h; ++r) {
            float* phase_row = buf.data() + row_phase * s.stride_w * size + phase_r * wph;
            if (++row_phase == s.stride_h) {
                row_phase = 0;
                ++phase_r;
            }
            const float* src = in + r * s.w;
            if (s.stride_w == 1) {
                std::copy(src, src + s.w, phase_row + s.pad_w);
                continue;
            }
            // Column phase b holds padded columns b, b + stride_w, ...: the input columns
            // c = b - pad_w + k * stride_w, written to consecutive places (no division per cell).
            for (std::int64_t b = 0; b < s.stride_w; ++b) {
                std::int64_t c = b - s.pad_w;
                std::int64_t at = 0;
                if (c < 0) { // skip the padding columns of this phase
                    const std::int64_t skip = (-c + s.stride_w - 1) / s.stride_w;
                    c += skip * s.stride_w;
                    at = skip;
                }
                float* dst = phase_row + b * size;
                for (; c < s.w; c += s.stride_w, ++at) {
                    dst[at] = src[c];
                }
            }
        }
    }

    const float* tap(std::int64_t t) const {
        return buf.data() + offset[static_cast<std::size_t>(t)];
    }
};

void depthwise_forward_wide(const float* x, const float* weight, const float* bias, float* y,
                            const GroupedConvShape& s, std::int64_t begin, std::int64_t end) {
    const bool avx2 = depthwise_avx2();
    const std::int64_t multiplier = s.c_out / s.c_in;
    Phases phases(s);
    std::vector<float> wide;
    std::int64_t built_plane = -1;
    for (std::int64_t plane = begin; plane < end; ++plane) {
        const std::int64_t image = plane / s.c_out;
        const std::int64_t co = plane % s.c_out;
        const std::int64_t source = image * s.c_in + co / multiplier;
        if (source != built_plane) { // output channels of one input channel share its phases
            phases.build(x + source * s.h * s.w);
            built_plane = source;
        }
        const std::int64_t wp = phases.wph;
        const std::int64_t length = s.h_out * wp;
        wide.assign(static_cast<std::size_t>(length), 0.0f);
        const float* taps = weight + co * s.kh * s.kw;
        for (std::int64_t i = 0; i < s.kh; ++i) {
            for (std::int64_t j = 0; j < s.kw; ++j) {
                row_axpy(avx2, wide.data(), phases.tap(i * s.kw + j), taps[i * s.kw + j], length);
            }
        }
        const float b = bias != nullptr ? bias[co] : 0.0f;
        float* out = y + plane * s.h_out * s.w_out;
        for (std::int64_t oh = 0; oh < s.h_out; ++oh) {
            const float* src = wide.data() + oh * wp;
            float* dst = out + oh * s.w_out;
            if (bias != nullptr) {
                for (std::int64_t ow = 0; ow < s.w_out; ++ow) {
                    dst[ow] = src[ow] + b;
                }
            } else {
                std::copy(src, src + s.w_out, dst);
            }
        }
    }
}

// The data gradient with stride 1 is a correlation of the gradient with the flipped taps: the
// gradient plane is padded by dil * (k - 1) - pad on each side (needs pad <= dil * (k - 1)), and
// input cell (ih, iw) of tap (i, j) reads padded element (ih + (kh-1-i) dil_h) * wq + iw +
// (kw-1-j) dil_w.
bool wide_backward_data_fits(const GroupedConvShape& s) {
    return unit_stride(s) && s.pad_h <= s.dilation_h * (s.kh - 1) &&
           s.pad_w <= s.dilation_w * (s.kw - 1);
}

void depthwise_backward_data_wide(const float* grad_y, const float* weight, float* grad_x,
                                  const GroupedConvShape& s, std::int64_t begin,
                                  std::int64_t end) {
    const bool avx2 = depthwise_avx2();
    const std::int64_t multiplier = s.c_out / s.c_in;
    const std::int64_t qh = s.dilation_h * (s.kh - 1) - s.pad_h;
    const std::int64_t qw = s.dilation_w * (s.kw - 1) - s.pad_w;
    const std::int64_t wq = s.w_out + 2 * qw; // = w + dil_w * (kw - 1)
    const std::int64_t length = s.h * wq;
    std::vector<float> pad, wide;
    for (std::int64_t plane = begin; plane < end; ++plane) {
        const std::int64_t image = plane / s.c_in;
        const std::int64_t c = plane % s.c_in;
        wide.assign(static_cast<std::size_t>(length), 0.0f);
        for (std::int64_t co = c * multiplier; co < (c + 1) * multiplier; ++co) {
            pad_plane(grad_y + (image * s.c_out + co) * s.h_out * s.w_out, s.h_out, s.w_out, qh, qw,
                      (s.kw - 1) * s.dilation_w, pad);
            const float* taps = weight + co * s.kh * s.kw;
            for (std::int64_t i = 0; i < s.kh; ++i) {
                for (std::int64_t j = 0; j < s.kw; ++j) {
                    row_axpy(avx2, wide.data(),
                             pad.data() + (s.kh - 1 - i) * s.dilation_h * wq +
                                 (s.kw - 1 - j) * s.dilation_w,
                             taps[i * s.kw + j], length);
                }
            }
        }
        float* dx = grad_x + plane * s.h * s.w;
        for (std::int64_t ih = 0; ih < s.h; ++ih) {
            std::copy(wide.data() + ih * wq, wide.data() + ih * wq + s.w, dx + ih * s.w);
        }
    }
}

// The weight gradient with stride 1: per image, the gradient laid out with the padded input's
// pitch (zeros in the junk columns), then one dot product per tap over the whole wide plane (in
// float), added over the images in double.
void depthwise_backward_weight_wide(const float* grad_y, const float* x, float* grad_weight,
                                    const GroupedConvShape& s, std::int64_t begin,
                                    std::int64_t end) {
    const bool avx2 = depthwise_avx2();
    const std::int64_t multiplier = s.c_out / s.c_in;
    const std::int64_t taps = s.kh * s.kw;
    Phases phases(s);
    std::vector<float> wide_dy;
    std::vector<double> total(static_cast<std::size_t>(taps));
    for (std::int64_t co = begin; co < end; ++co) {
        std::fill(total.begin(), total.end(), 0.0);
        for (std::int64_t image = 0; image < s.n; ++image) {
            phases.build(x + (image * s.c_in + co / multiplier) * s.h * s.w);
            const std::int64_t wp = phases.wph;
            const std::int64_t length = s.h_out * wp;
            wide_dy.assign(static_cast<std::size_t>(length), 0.0f);
            const float* dy = grad_y + (image * s.c_out + co) * s.h_out * s.w_out;
            for (std::int64_t oh = 0; oh < s.h_out; ++oh) {
                std::copy(dy + oh * s.w_out, dy + (oh + 1) * s.w_out, wide_dy.data() + oh * wp);
            }
            for (std::int64_t i = 0; i < s.kh; ++i) {
                for (std::int64_t j = 0; j < s.kw; ++j) {
                    total[static_cast<std::size_t>(i * s.kw + j)] +=
                        row_dot(avx2, wide_dy.data(), phases.tap(i * s.kw + j), length);
                }
            }
        }
        for (std::int64_t t = 0; t < taps; ++t) {
            grad_weight[co * taps + t] = static_cast<float>(total[static_cast<std::size_t>(t)]);
        }
    }
}

// Output planes [begin, end) of y, a plane being (image, output channel).
void depthwise_forward_planes(const float* x, const float* weight, const float* bias, float* y,
                              const GroupedConvShape& s, std::int64_t begin, std::int64_t end) {
    depthwise_forward_wide(x, weight, bias, y, s, begin, end); // every stride (phase planes)
}

// Input planes [begin, end) of grad_x, a plane being (image, input channel).
void depthwise_backward_data_planes(const float* grad_y, const float* weight, float* grad_x,
                                    const GroupedConvShape& s, std::int64_t begin,
                                    std::int64_t end) {
    if (wide_backward_data_fits(s)) {
        depthwise_backward_data_wide(grad_y, weight, grad_x, s, begin, end);
        return;
    }
    const std::int64_t multiplier = s.c_out / s.c_in;
    const bool avx2 = depthwise_avx2();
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
                        if (s.stride_w == 1) {
                            row_axpy(avx2, row + cols.lo, src + cols.lo, tap, cols.hi - cols.lo);
                            continue;
                        }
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
    depthwise_backward_weight_wide(grad_y, x, grad_weight, s, begin, end); // every stride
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

// ---- Forward in tiles of output pixels -----------------------------------------------------
//
// The work is (image, group, tile of output pixels): each task builds the column block of its tile
// (K x T floats) and runs the single-threaded packed GEMM into the tile's columns of the output.
// The sequential kernel walks the same tiles in the same order, so the parallel one gives the same
// bits; and a batch smaller than the thread count still has enough tasks (8 images x 25 tiles for
// a 56 x 56 layer).

// Output pixels per tile: the column block aims at about 192 KB, between 64 and 512 pixels and a
// multiple of 16 (the GEMM's tile width); never more than the image.
std::int64_t tile_pixels(const GroupSizes& g) {
    std::int64_t t = (std::int64_t{49152} / std::max<std::int64_t>(g.k, 1)) / 16 * 16;
    t = std::min<std::int64_t>(std::max<std::int64_t>(t, 64), 512);
    return std::max<std::int64_t>(1, std::min(t, g.p));
}

// im2col of output pixels [q0, q1) of one group of one image: cols [K, q1 - q0].
void im2col_tile(const float* image, float* cols, const GroupedConvShape& s, std::int64_t cig,
                 std::int64_t q0, std::int64_t q1) {
    const std::int64_t n = q1 - q0;
    for (std::int64_t c = 0; c < cig; ++c) {
        for (std::int64_t i = 0; i < s.kh; ++i) {
            for (std::int64_t j = 0; j < s.kw; ++j) {
                float* dst = cols + ((c * s.kh + i) * s.kw + j) * n;
                const ColumnRange range = valid_columns(s, j);
                std::int64_t oh = q0 / s.w_out;
                std::int64_t ow = q0 % s.w_out;
                for (std::int64_t q = q0; q < q1; ++oh, ow = 0) {
                    const std::int64_t end = std::min(s.w_out, ow + (q1 - q));
                    float* out = dst + (q - q0) - ow;
                    const std::int64_t ih = oh * s.stride_h - s.pad_h + i * s.dilation_h;
                    if (ih < 0 || ih >= s.h) {
                        std::fill(out + ow, out + end, 0.0f);
                    } else {
                        const float* row =
                            image + (c * s.h + ih) * s.w + j * s.dilation_w - s.pad_w;
                        const std::int64_t lo = std::max(ow, range.lo);
                        const std::int64_t hi = std::min(end, range.hi);
                        std::fill(out + ow, out + std::max(ow, std::min(lo, end)), 0.0f);
                        for (std::int64_t k = lo; k < hi; ++k) {
                            out[k] = row[k * s.stride_w];
                        }
                        std::fill(out + std::max(hi, ow), out + end, 0.0f);
                    }
                    q += end - ow;
                }
            }
        }
    }
}

// Task `task` = (item, tile) of the forward pass.
void forward_task(const float* x, const float* weight, const float* bias, float* y,
                  const GroupedConvShape& s, std::int64_t task, std::int64_t tiles,
                  std::int64_t tile, std::vector<float>& cols) {
    const GroupSizes g = group_sizes(s);
    const std::int64_t item = task / tiles;
    const std::int64_t image = item / s.groups;
    const std::int64_t group = item % s.groups;
    const std::int64_t q0 = (task % tiles) * tile;
    const std::int64_t q1 = std::min(g.p, q0 + tile);
    const std::int64_t n = q1 - q0;
    cols.resize(static_cast<std::size_t>(g.k * n));
    im2col_tile(x + (image * s.c_in + group * g.cig) * s.h * s.w, cols.data(), s, g.cig, q0, q1);
    float* out = y + (image * s.c_out + group * g.cog) * g.p + q0;
    matmul_f32_packed_strided(weight + group * g.cog * g.k, g.k, 1, cols.data(), n, 1, out, g.p,
                              g.cog, n, g.k);
    if (bias != nullptr) {
        for (std::int64_t co = 0; co < g.cog; ++co) {
            const float b = bias[group * g.cog + co];
            float* row = out + co * g.p;
            for (std::int64_t q = 0; q < n; ++q) {
                row[q] += b;
            }
        }
    }
}

void forward_tiled(bool parallel, const float* x, const float* weight, const float* bias, float* y,
                   const GroupedConvShape& s) {
    const GroupSizes g = group_sizes(s);
    if (g.p == 0 || s.n * s.c_out == 0) {
        return;
    }
    const std::int64_t tile = tile_pixels(g);
    const std::int64_t tiles = (g.p + tile - 1) / tile;
    const std::int64_t tasks = s.n * s.groups * tiles;
    auto run = [&](std::int64_t b, std::int64_t e) {
        std::vector<float> cols;
        for (std::int64_t task = b; task < e; ++task) {
            forward_task(x, weight, bias, y, s, task, tiles, tile, cols);
        }
    };
    if (parallel) {
        parallel_for(tasks, 1, run);
    } else {
        run(0, tasks);
    }
}

// Backward data with stride 1 (and pad <= dil * (k - 1)) is a forward convolution of grad_y with
// the flipped, transposed weight: grad_x = conv(grad_y, w', pad' = dil (k - 1) - pad, same dilation
// and groups), w'[ci, co_local, i, j] = w[g * cog + co_local, ci_local, kh-1-i, kw-1-j]. It then
// runs on the tiled forward kernel.
bool backward_data_as_forward(const GroupedConvShape& s) {
    return s.stride_h == 1 && s.stride_w == 1 && s.pad_h <= s.dilation_h * (s.kh - 1) &&
           s.pad_w <= s.dilation_w * (s.kw - 1);
}

void backward_data_by_forward(bool parallel, const float* grad_y, const float* weight,
                              float* grad_x, const GroupedConvShape& s) {
    const GroupSizes g = group_sizes(s);
    GroupedConvShape t;
    t.n = s.n;
    t.c_in = s.c_out;
    t.h = s.h_out;
    t.w = s.w_out;
    t.c_out = s.c_in;
    t.kh = s.kh;
    t.kw = s.kw;
    t.pad_h = s.dilation_h * (s.kh - 1) - s.pad_h;
    t.pad_w = s.dilation_w * (s.kw - 1) - s.pad_w;
    t.dilation_h = s.dilation_h;
    t.dilation_w = s.dilation_w;
    t.groups = s.groups;
    t.h_out = s.h;
    t.w_out = s.w;
    const std::int64_t taps = s.kh * s.kw;
    std::vector<float> flipped(static_cast<std::size_t>(s.c_in * g.cog * taps));
    for (std::int64_t ci = 0; ci < s.c_in; ++ci) {
        const std::int64_t group = ci / g.cig;
        const std::int64_t ci_local = ci % g.cig;
        for (std::int64_t col = 0; col < g.cog; ++col) {
            const float* src = weight + ((group * g.cog + col) * g.cig + ci_local) * taps;
            float* dst = flipped.data() + (ci * g.cog + col) * taps;
            for (std::int64_t t_idx = 0; t_idx < taps; ++t_idx) {
                dst[t_idx] = src[taps - 1 - t_idx]; // (kh-1-i, kw-1-j) is the reversed order
            }
        }
    }
    forward_tiled(parallel, grad_y, flipped.data(), nullptr, grad_x, t);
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
    forward_tiled(false, x, weight, bias, y, s);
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
    forward_tiled(true, x, weight, bias, y, s);
}

void conv2d_grouped_backward_data_f32_sequential(const float* grad_y, const float* weight,
                                                 float* grad_x, const GroupedConvShape& s) {
    if (is_depthwise(s)) {
        depthwise_backward_data_planes(grad_y, weight, grad_x, s, 0, s.n * s.c_in);
        return;
    }
    if (backward_data_as_forward(s)) {
        backward_data_by_forward(false, grad_y, weight, grad_x, s);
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
    if (backward_data_as_forward(s)) {
        backward_data_by_forward(true, grad_y, weight, grad_x, s);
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
