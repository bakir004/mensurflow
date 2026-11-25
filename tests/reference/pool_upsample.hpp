// Direct references for adaptive average pooling, global max pooling and 2-D upsampling over NCHW
// planes (double arithmetic unless the definition itself is in float).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace reference {

struct Planes {
    std::int64_t planes = 0, h = 0, w = 0;
};

inline std::vector<double> adaptive_avg_pool2d(const std::vector<float>& x, const Planes& p,
                                               std::int64_t oh_count, std::int64_t ow_count) {
    std::vector<double> y;
    for (std::int64_t pl = 0; pl < p.planes; ++pl) {
        for (std::int64_t oh = 0; oh < oh_count; ++oh) {
            const std::int64_t r0 = static_cast<std::int64_t>(std::floor(
                static_cast<double>(oh * p.h) / static_cast<double>(oh_count)));
            const std::int64_t r1 = static_cast<std::int64_t>(std::ceil(
                static_cast<double>((oh + 1) * p.h) / static_cast<double>(oh_count)));
            for (std::int64_t ow = 0; ow < ow_count; ++ow) {
                const std::int64_t c0 = static_cast<std::int64_t>(std::floor(
                    static_cast<double>(ow * p.w) / static_cast<double>(ow_count)));
                const std::int64_t c1 = static_cast<std::int64_t>(std::ceil(
                    static_cast<double>((ow + 1) * p.w) / static_cast<double>(ow_count)));
                double s = 0.0;
                for (std::int64_t r = r0; r < r1; ++r) {
                    for (std::int64_t c = c0; c < c1; ++c) {
                        s += x[static_cast<std::size_t>((pl * p.h + r) * p.w + c)];
                    }
                }
                y.push_back(s / static_cast<double>((r1 - r0) * (c1 - c0)));
            }
        }
    }
    return y;
}

// The source index of PyTorch's mode="nearest" (float scale in / out).
inline std::int64_t nearest_index(std::int64_t o, std::int64_t in, std::int64_t out) {
    const float scale = static_cast<float>(in) / static_cast<float>(out);
    return std::min(static_cast<std::int64_t>(std::floor(static_cast<float>(o) * scale)), in - 1);
}

inline std::vector<double> upsample_nearest2d(const std::vector<float>& x, const Planes& p,
                                              std::int64_t h_out, std::int64_t w_out) {
    std::vector<double> y;
    for (std::int64_t pl = 0; pl < p.planes; ++pl) {
        for (std::int64_t oh = 0; oh < h_out; ++oh) {
            for (std::int64_t ow = 0; ow < w_out; ++ow) {
                y.push_back(x[static_cast<std::size_t>(
                    (pl * p.h + nearest_index(oh, p.h, h_out)) * p.w +
                    nearest_index(ow, p.w, w_out))]);
            }
        }
    }
    return y;
}

// Source coordinate of bilinear interpolation, in double.
inline double linear_source(std::int64_t o, std::int64_t in, std::int64_t out, bool align) {
    if (align) {
        return out > 1 ? static_cast<double>(o) * static_cast<double>(in - 1) /
                             static_cast<double>(out - 1)
                       : 0.0;
    }
    return std::max(0.0, (static_cast<double>(o) + 0.5) * static_cast<double>(in) /
                                 static_cast<double>(out) -
                             0.5);
}

inline std::vector<double> upsample_bilinear2d(const std::vector<float>& x, const Planes& p,
                                               std::int64_t h_out, std::int64_t w_out,
                                               bool align) {
    std::vector<double> y;
    for (std::int64_t pl = 0; pl < p.planes; ++pl) {
        auto at = [&](std::int64_t r, std::int64_t c) {
            return static_cast<double>(x[static_cast<std::size_t>((pl * p.h + r) * p.w + c)]);
        };
        for (std::int64_t oh = 0; oh < h_out; ++oh) {
            const double sr = linear_source(oh, p.h, h_out, align);
            const std::int64_t r0 = std::min(static_cast<std::int64_t>(sr), p.h - 1);
            const std::int64_t r1 = std::min(r0 + 1, p.h - 1);
            const double fr = sr - static_cast<double>(r0);
            for (std::int64_t ow = 0; ow < w_out; ++ow) {
                const double sc = linear_source(ow, p.w, w_out, align);
                const std::int64_t c0 = std::min(static_cast<std::int64_t>(sc), p.w - 1);
                const std::int64_t c1 = std::min(c0 + 1, p.w - 1);
                const double fc = sc - static_cast<double>(c0);
                y.push_back((1 - fr) * ((1 - fc) * at(r0, c0) + fc * at(r0, c1)) +
                            fr * ((1 - fc) * at(r1, c0) + fc * at(r1, c1)));
            }
        }
    }
    return y;
}

} // namespace reference
