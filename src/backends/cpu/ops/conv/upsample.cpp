#include "backends/cpu/ops/conv/upsample.hpp"

#include "backends/cpu/parallel.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace mensurflow::cpu {

namespace {

constexpr std::int64_t min_piece_elements = std::int64_t{1} << 14;

std::int64_t nearest_source(std::int64_t out_index, std::int64_t in, std::int64_t out) {
    const float scale = static_cast<float>(in) / static_cast<float>(out);
    const auto src = static_cast<std::int64_t>(static_cast<float>(out_index) * scale);
    return std::min(src, in - 1);
}

std::vector<std::int64_t> nearest_table(std::int64_t in, std::int64_t out) {
    std::vector<std::int64_t> table(static_cast<std::size_t>(out));
    for (std::int64_t o = 0; o < out; ++o) {
        table[static_cast<std::size_t>(o)] = nearest_source(o, in, out);
    }
    return table;
}

// For each input index, the outputs [first, last) that read it (the map is non-decreasing).
struct Range {
    std::int64_t first = 0, last = 0;
};

std::vector<Range> nearest_inverse(const std::vector<std::int64_t>& table, std::int64_t in) {
    std::vector<Range> ranges(static_cast<std::size_t>(in));
    for (std::size_t o = table.size(); o-- > 0;) {
        Range& r = ranges[static_cast<std::size_t>(table[o])];
        if (r.last == 0) {
            r.last = static_cast<std::int64_t>(o) + 1;
        }
        r.first = static_cast<std::int64_t>(o);
    }
    return ranges;
}

// The two source cells and weights of one bilinear output index.
struct Linear {
    std::int64_t i0 = 0, i1 = 0;
    float w0 = 1.0f, w1 = 0.0f;
};

std::vector<Linear> linear_table(std::int64_t in, std::int64_t out, bool align_corners) {
    std::vector<Linear> table(static_cast<std::size_t>(out));
    float scale;
    if (align_corners) {
        scale = out > 1 ? static_cast<float>(in - 1) / static_cast<float>(out - 1) : 0.0f;
    } else {
        scale = static_cast<float>(in) / static_cast<float>(out);
    }
    for (std::int64_t o = 0; o < out; ++o) {
        float src;
        if (align_corners) {
            src = scale * static_cast<float>(o);
        } else {
            src = scale * (static_cast<float>(o) + 0.5f) - 0.5f;
            src = src < 0.0f ? 0.0f : src;
        }
        Linear& l = table[static_cast<std::size_t>(o)];
        l.i0 = std::min(static_cast<std::int64_t>(src), in - 1);
        l.i1 = l.i0 + (l.i0 < in - 1 ? 1 : 0);
        l.w1 = src - static_cast<float>(l.i0);
        l.w0 = 1.0f - l.w1;
    }
    return table;
}

void nearest_rows(const float* x, float* y, const UpsampleShape& s,
                  const std::vector<std::int64_t>& rows, const std::vector<std::int64_t>& cols,
                  std::int64_t begin, std::int64_t end) {
    for (std::int64_t row = begin; row < end; ++row) {
        const std::int64_t plane = row / s.h_out;
        const std::int64_t oh = row % s.h_out;
        const float* in = x + (plane * s.h + rows[static_cast<std::size_t>(oh)]) * s.w;
        float* out = y + row * s.w_out;
        for (std::int64_t ow = 0; ow < s.w_out; ++ow) {
            out[ow] = in[cols[static_cast<std::size_t>(ow)]];
        }
    }
}

void nearest_backward_rows(const float* grad_y, float* grad_x, const UpsampleShape& s,
                           const std::vector<Range>& rows, const std::vector<Range>& cols,
                           std::int64_t begin, std::int64_t end) {
    for (std::int64_t row = begin; row < end; ++row) {
        const std::int64_t plane = row / s.h;
        const std::int64_t ih = row % s.h;
        const Range rr = rows[static_cast<std::size_t>(ih)];
        const float* g = grad_y + plane * s.h_out * s.w_out;
        float* out = grad_x + row * s.w;
        for (std::int64_t iw = 0; iw < s.w; ++iw) {
            const Range cr = cols[static_cast<std::size_t>(iw)];
            double total = 0.0;
            for (std::int64_t oh = rr.first; oh < rr.last; ++oh) {
                for (std::int64_t ow = cr.first; ow < cr.last; ++ow) {
                    total += g[oh * s.w_out + ow];
                }
            }
            out[iw] = static_cast<float>(total);
        }
    }
}

void bilinear_rows(const float* x, float* y, const UpsampleShape& s,
                   const std::vector<Linear>& rows, const std::vector<Linear>& cols,
                   std::int64_t begin, std::int64_t end) {
    for (std::int64_t row = begin; row < end; ++row) {
        const std::int64_t plane = row / s.h_out;
        const Linear& r = rows[static_cast<std::size_t>(row % s.h_out)];
        const float* top = x + (plane * s.h + r.i0) * s.w;
        const float* bottom = x + (plane * s.h + r.i1) * s.w;
        float* out = y + row * s.w_out;
        for (std::int64_t ow = 0; ow < s.w_out; ++ow) {
            const Linear& c = cols[static_cast<std::size_t>(ow)];
            out[ow] = r.w0 * (c.w0 * top[c.i0] + c.w1 * top[c.i1]) +
                      r.w1 * (c.w0 * bottom[c.i0] + c.w1 * bottom[c.i1]);
        }
    }
}

void bilinear_backward_planes(const float* grad_y, float* grad_x, const UpsampleShape& s,
                              const std::vector<Linear>& rows, const std::vector<Linear>& cols,
                              std::int64_t begin, std::int64_t end) {
    for (std::int64_t plane = begin; plane < end; ++plane) {
        float* dx = grad_x + plane * s.h * s.w;
        std::fill(dx, dx + s.h * s.w, 0.0f);
        const float* g = grad_y + plane * s.h_out * s.w_out;
        for (std::int64_t oh = 0; oh < s.h_out; ++oh) {
            const Linear& r = rows[static_cast<std::size_t>(oh)];
            float* top = dx + r.i0 * s.w;
            float* bottom = dx + r.i1 * s.w;
            for (std::int64_t ow = 0; ow < s.w_out; ++ow) {
                const Linear& c = cols[static_cast<std::size_t>(ow)];
                const float v = g[oh * s.w_out + ow];
                top[c.i0] += r.w0 * c.w0 * v;
                top[c.i1] += r.w0 * c.w1 * v;
                bottom[c.i0] += r.w1 * c.w0 * v;
                bottom[c.i1] += r.w1 * c.w1 * v;
            }
        }
    }
}

} // namespace

void upsample_nearest2d_f32_sequential(const float* x, float* y, const UpsampleShape& s) {
    nearest_rows(x, y, s, nearest_table(s.h, s.h_out), nearest_table(s.w, s.w_out), 0,
                 s.n * s.c * s.h_out);
}

void upsample_nearest2d_f32_parallel(const float* x, float* y, const UpsampleShape& s) {
    const auto rows = nearest_table(s.h, s.h_out);
    const auto cols = nearest_table(s.w, s.w_out);
    parallel_for(s.n * s.c * s.h_out, grain_for(min_piece_elements, s.w_out),
                 [&](std::int64_t b, std::int64_t e) { nearest_rows(x, y, s, rows, cols, b, e); });
}

void upsample_nearest2d_backward_f32_sequential(const float* grad_y, float* grad_x,
                                                const UpsampleShape& s) {
    const auto rows = nearest_inverse(nearest_table(s.h, s.h_out), s.h);
    const auto cols = nearest_inverse(nearest_table(s.w, s.w_out), s.w);
    nearest_backward_rows(grad_y, grad_x, s, rows, cols, 0, s.n * s.c * s.h);
}

void upsample_nearest2d_backward_f32_parallel(const float* grad_y, float* grad_x,
                                              const UpsampleShape& s) {
    const auto rows = nearest_inverse(nearest_table(s.h, s.h_out), s.h);
    const auto cols = nearest_inverse(nearest_table(s.w, s.w_out), s.w);
    const std::int64_t cost = std::max<std::int64_t>(s.w, s.w_out * (s.h_out / s.h + 1));
    parallel_for(s.n * s.c * s.h, grain_for(min_piece_elements, cost),
                 [&](std::int64_t b, std::int64_t e) {
                     nearest_backward_rows(grad_y, grad_x, s, rows, cols, b, e);
                 });
}

void upsample_bilinear2d_f32_sequential(const float* x, float* y, const UpsampleShape& s) {
    bilinear_rows(x, y, s, linear_table(s.h, s.h_out, s.align_corners),
                  linear_table(s.w, s.w_out, s.align_corners), 0, s.n * s.c * s.h_out);
}

void upsample_bilinear2d_f32_parallel(const float* x, float* y, const UpsampleShape& s) {
    const auto rows = linear_table(s.h, s.h_out, s.align_corners);
    const auto cols = linear_table(s.w, s.w_out, s.align_corners);
    parallel_for(s.n * s.c * s.h_out, grain_for(min_piece_elements, s.w_out),
                 [&](std::int64_t b, std::int64_t e) { bilinear_rows(x, y, s, rows, cols, b, e); });
}

void upsample_bilinear2d_backward_f32_sequential(const float* grad_y, float* grad_x,
                                                 const UpsampleShape& s) {
    bilinear_backward_planes(grad_y, grad_x, s, linear_table(s.h, s.h_out, s.align_corners),
                             linear_table(s.w, s.w_out, s.align_corners), 0, s.n * s.c);
}

void upsample_bilinear2d_backward_f32_parallel(const float* grad_y, float* grad_x,
                                               const UpsampleShape& s) {
    const auto rows = linear_table(s.h, s.h_out, s.align_corners);
    const auto cols = linear_table(s.w, s.w_out, s.align_corners);
    parallel_for(s.n * s.c, grain_for(min_piece_elements, s.h_out * s.w_out),
                 [&](std::int64_t b, std::int64_t e) {
                     bilinear_backward_planes(grad_y, grad_x, s, rows, cols, b, e);
                 });
}

} // namespace mensurflow::cpu
