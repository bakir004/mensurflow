#include "backends/cpu/ops/conv/adaptive_pool.hpp"

#include "backends/cpu/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mensurflow::cpu {

namespace {

constexpr std::int64_t min_piece_elements = std::int64_t{1} << 14;

std::int64_t bin_start(std::int64_t o, std::int64_t in, std::int64_t out) { return o * in / out; }
std::int64_t bin_end(std::int64_t o, std::int64_t in, std::int64_t out) {
    return ((o + 1) * in + out - 1) / out;
}

// The sum of x[r0 .. r1) x [c0 .. c1) of a plane with row length w, in double: four lanes per
// row, merged per row, rows added in order.
double window_sum(const float* plane, std::int64_t w, std::int64_t r0, std::int64_t r1,
                  std::int64_t c0, std::int64_t c1) {
    double total = 0.0;
    for (std::int64_t r = r0; r < r1; ++r) {
        const float* row = plane + r * w;
        double lane[4] = {0.0, 0.0, 0.0, 0.0};
        std::int64_t c = c0;
        for (; c + 4 <= c1; c += 4) {
            lane[0] += row[c];
            lane[1] += row[c + 1];
            lane[2] += row[c + 2];
            lane[3] += row[c + 3];
        }
        for (std::int64_t l = 0; c < c1; ++c, ++l) {
            lane[l] += row[c];
        }
        total += (lane[0] + lane[1]) + (lane[2] + lane[3]);
    }
    return total;
}

// Output rows [begin, end) of all planes, a row being (plane, oh).
void avg_rows(const float* x, float* y, const AdaptivePoolShape& s, std::int64_t begin,
              std::int64_t end) {
    for (std::int64_t row = begin; row < end; ++row) {
        const std::int64_t plane = row / s.h_out;
        const std::int64_t oh = row % s.h_out;
        const float* in = x + plane * s.h * s.w;
        const std::int64_t r0 = bin_start(oh, s.h, s.h_out);
        const std::int64_t r1 = bin_end(oh, s.h, s.h_out);
        float* out = y + row * s.w_out;
        for (std::int64_t ow = 0; ow < s.w_out; ++ow) {
            const std::int64_t c0 = bin_start(ow, s.w, s.w_out);
            const std::int64_t c1 = bin_end(ow, s.w, s.w_out);
            out[ow] = static_cast<float>(window_sum(in, s.w, r0, r1, c0, c1) /
                                         static_cast<double>((r1 - r0) * (c1 - c0)));
        }
    }
}

// The output bins [lo, hi] that contain input index i (bins are monotone in both ends).
struct BinRange {
    std::int64_t lo = 0, hi = -1;
};

std::vector<BinRange> bins_containing(std::int64_t in, std::int64_t out) {
    std::vector<BinRange> ranges(static_cast<std::size_t>(in));
    for (std::int64_t o = 0; o < out; ++o) {
        for (std::int64_t i = bin_start(o, in, out); i < bin_end(o, in, out); ++i) {
            BinRange& r = ranges[static_cast<std::size_t>(i)];
            if (r.hi < r.lo) {
                r.lo = o;
            }
            r.hi = o;
        }
    }
    return ranges;
}

// 1 / (bin size) for every output index.
std::vector<double> inverse_sizes(std::int64_t in, std::int64_t out) {
    std::vector<double> inv(static_cast<std::size_t>(out));
    for (std::int64_t o = 0; o < out; ++o) {
        inv[static_cast<std::size_t>(o)] =
            1.0 / static_cast<double>(bin_end(o, in, out) - bin_start(o, in, out));
    }
    return inv;
}

// Input rows [begin, end) of all planes, a row being (plane, ih). For one input row, first the
// column vector r[ow] = sum over the bins oh containing ih of grad[oh, ow] / rows(oh), then each
// cell sums r[ow] / cols(ow) over the column bins containing it (both in double, increasing order).
void avg_backward_rows(const float* grad_y, float* grad_x, const AdaptivePoolShape& s,
                       const std::vector<BinRange>& row_bins,
                       const std::vector<BinRange>& col_bins, const std::vector<double>& inv_rows,
                       const std::vector<double>& inv_cols, std::int64_t begin,
                       std::int64_t end) {
    std::vector<double> r(static_cast<std::size_t>(s.w_out));
    for (std::int64_t row = begin; row < end; ++row) {
        const std::int64_t plane = row / s.h;
        const std::int64_t ih = row % s.h;
        const float* g = grad_y + plane * s.h_out * s.w_out;
        const BinRange rb = row_bins[static_cast<std::size_t>(ih)];
        std::fill(r.begin(), r.end(), 0.0);
        for (std::int64_t oh = rb.lo; oh <= rb.hi; ++oh) {
            const double scale = inv_rows[static_cast<std::size_t>(oh)];
            const float* grow = g + oh * s.w_out;
            for (std::int64_t ow = 0; ow < s.w_out; ++ow) {
                r[static_cast<std::size_t>(ow)] += static_cast<double>(grow[ow]) * scale;
            }
        }
        for (std::int64_t ow = 0; ow < s.w_out; ++ow) {
            r[static_cast<std::size_t>(ow)] *= inv_cols[static_cast<std::size_t>(ow)];
        }
        float* out = grad_x + row * s.w;
        for (std::int64_t iw = 0; iw < s.w; ++iw) {
            const BinRange cb = col_bins[static_cast<std::size_t>(iw)];
            double total = 0.0;
            for (std::int64_t ow = cb.lo; ow <= cb.hi; ++ow) {
                total += r[static_cast<std::size_t>(ow)];
            }
            out[iw] = static_cast<float>(total);
        }
    }
}

// Bins that tile the input exactly (h % h_out == 0 and w % w_out == 0, which includes the global
// pool): every cell is in one bin, so it gets that bin's gradient times 1 / rows times 1 / cols,
// the same arithmetic as avg_backward_rows. Planes [begin, end).
bool tiles_exactly(const AdaptivePoolShape& s) { return s.h % s.h_out == 0 && s.w % s.w_out == 0; }

void avg_backward_tiled_planes(const float* grad_y, float* grad_x, const AdaptivePoolShape& s,
                               std::int64_t begin, std::int64_t end) {
    const std::int64_t bh = s.h / s.h_out, bw = s.w / s.w_out;
    const double inv_r = 1.0 / static_cast<double>(bh), inv_c = 1.0 / static_cast<double>(bw);
    for (std::int64_t plane = begin; plane < end; ++plane) {
        const float* g = grad_y + plane * s.h_out * s.w_out;
        float* out = grad_x + plane * s.h * s.w;
        for (std::int64_t oh = 0; oh < s.h_out; ++oh) {
            float* first = out + oh * bh * s.w;
            for (std::int64_t ow = 0; ow < s.w_out; ++ow) {
                const auto v = static_cast<float>(static_cast<double>(g[oh * s.w_out + ow]) *
                                                  inv_r * inv_c);
                std::fill(first + ow * bw, first + (ow + 1) * bw, v);
            }
            for (std::int64_t r = 1; r < bh; ++r) {
                std::copy(first, first + s.w, first + r * s.w);
            }
        }
    }
}

void max_planes(const float* x, float* y, std::int64_t* indices, const AdaptivePoolShape& s,
                std::int64_t begin, std::int64_t end) {
    const std::int64_t size = s.h * s.w;
    for (std::int64_t plane = begin; plane < end; ++plane) {
        const float* in = x + plane * size;
        float best = in[0];
        std::int64_t at = 0;
        if (!std::isnan(best)) {
            for (std::int64_t k = 1; k < size; ++k) {
                const float v = in[k];
                if (v > best || std::isnan(v)) {
                    best = v;
                    at = k;
                    if (std::isnan(v)) {
                        break;
                    }
                }
            }
        }
        y[plane] = best;
        indices[plane] = at;
    }
}

void max_backward_planes(const float* grad_y, const std::int64_t* indices, float* grad_x,
                         const AdaptivePoolShape& s, std::int64_t begin, std::int64_t end) {
    const std::int64_t size = s.h * s.w;
    for (std::int64_t plane = begin; plane < end; ++plane) {
        float* out = grad_x + plane * size;
        std::memset(out, 0, static_cast<std::size_t>(size) * sizeof(float));
        out[indices[plane]] = grad_y[plane];
    }
}

} // namespace

void adaptive_avg_pool2d_f32_sequential(const float* x, float* y, const AdaptivePoolShape& s) {
    avg_rows(x, y, s, 0, s.n * s.c * s.h_out);
}

void adaptive_avg_pool2d_f32_parallel(const float* x, float* y, const AdaptivePoolShape& s) {
    const std::int64_t rows = s.n * s.c * s.h_out;
    // One output row reads about (h / h_out + 1) * w input cells.
    const std::int64_t cost = (s.h / s.h_out + 1) * s.w;
    parallel_for(rows, grain_for(min_piece_elements, cost),
                 [&](std::int64_t b, std::int64_t e) { avg_rows(x, y, s, b, e); });
}

void adaptive_avg_pool2d_backward_f32_sequential(const float* grad_y, float* grad_x,
                                                 const AdaptivePoolShape& s) {
    if (tiles_exactly(s)) {
        avg_backward_tiled_planes(grad_y, grad_x, s, 0, s.n * s.c);
        return;
    }
    const auto row_bins = bins_containing(s.h, s.h_out);
    const auto col_bins = bins_containing(s.w, s.w_out);
    avg_backward_rows(grad_y, grad_x, s, row_bins, col_bins, inverse_sizes(s.h, s.h_out),
                      inverse_sizes(s.w, s.w_out), 0, s.n * s.c * s.h);
}

void adaptive_avg_pool2d_backward_f32_parallel(const float* grad_y, float* grad_x,
                                               const AdaptivePoolShape& s) {
    if (tiles_exactly(s)) {
        parallel_for(s.n * s.c, grain_for(min_piece_elements, s.h * s.w),
                     [&](std::int64_t b, std::int64_t e) {
                         avg_backward_tiled_planes(grad_y, grad_x, s, b, e);
                     });
        return;
    }
    const auto row_bins = bins_containing(s.h, s.h_out);
    const auto col_bins = bins_containing(s.w, s.w_out);
    const auto inv_rows = inverse_sizes(s.h, s.h_out);
    const auto inv_cols = inverse_sizes(s.w, s.w_out);
    parallel_for(s.n * s.c * s.h, grain_for(min_piece_elements, s.w + s.w_out),
                 [&](std::int64_t b, std::int64_t e) {
                     avg_backward_rows(grad_y, grad_x, s, row_bins, col_bins, inv_rows, inv_cols,
                                       b, e);
                 });
}

void global_max_pool2d_f32_sequential(const float* x, float* y, std::int64_t* indices,
                                      const AdaptivePoolShape& s) {
    max_planes(x, y, indices, s, 0, s.n * s.c);
}

void global_max_pool2d_f32_parallel(const float* x, float* y, std::int64_t* indices,
                                    const AdaptivePoolShape& s) {
    parallel_for(s.n * s.c, grain_for(min_piece_elements, s.h * s.w),
                 [&](std::int64_t b, std::int64_t e) { max_planes(x, y, indices, s, b, e); });
}

void global_max_pool2d_backward_f32_sequential(const float* grad_y, const std::int64_t* indices,
                                               float* grad_x, const AdaptivePoolShape& s) {
    max_backward_planes(grad_y, indices, grad_x, s, 0, s.n * s.c);
}

void global_max_pool2d_backward_f32_parallel(const float* grad_y, const std::int64_t* indices,
                                             float* grad_x, const AdaptivePoolShape& s) {
    parallel_for(s.n * s.c, grain_for(min_piece_elements, s.h * s.w),
                 [&](std::int64_t b, std::int64_t e) {
                     max_backward_planes(grad_y, indices, grad_x, s, b, e);
                 });
}

} // namespace mensurflow::cpu
