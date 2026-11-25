// Direct double-precision references for 2-D convolution with stride, padding, dilation and groups
// (NCHW), its data and weight gradients, and the transposed convolution. Plain nested loops over
// the definition; no im2col.
#pragma once

#include <cstdint>
#include <vector>

namespace reference {

struct ConvConfig {
    std::int64_t n, c_in, h, w, c_out, kh, kw;
    std::int64_t stride_h = 1, stride_w = 1, pad_h = 0, pad_w = 0, dil_h = 1, dil_w = 1,
                 groups = 1;
    std::int64_t h_out() const {
        return (h + 2 * pad_h - dil_h * (kh - 1) - 1) / stride_h + 1;
    }
    std::int64_t w_out() const {
        return (w + 2 * pad_w - dil_w * (kw - 1) - 1) / stride_w + 1;
    }
};

// Calls f(n, co, oh, ow, ci, i, j, ih, iw) for every term of the convolution sum that reads an
// input cell inside the image (the weight's channel is ci - g * c_in / groups).
template <typename F> void for_each_term(const ConvConfig& c, F f) {
    const std::int64_t cig = c.c_in / c.groups, cog = c.c_out / c.groups;
    for (std::int64_t n = 0; n < c.n; ++n) {
        for (std::int64_t co = 0; co < c.c_out; ++co) {
            const std::int64_t g = co / cog;
            for (std::int64_t oh = 0; oh < c.h_out(); ++oh) {
                for (std::int64_t ow = 0; ow < c.w_out(); ++ow) {
                    for (std::int64_t cl = 0; cl < cig; ++cl) {
                        for (std::int64_t i = 0; i < c.kh; ++i) {
                            for (std::int64_t j = 0; j < c.kw; ++j) {
                                const std::int64_t ih = oh * c.stride_h - c.pad_h + i * c.dil_h;
                                const std::int64_t iw = ow * c.stride_w - c.pad_w + j * c.dil_w;
                                if (ih >= 0 && ih < c.h && iw >= 0 && iw < c.w) {
                                    f(n, co, oh, ow, g * cig + cl, cl, i, j, ih, iw);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

inline std::size_t x_at(const ConvConfig& c, std::int64_t n, std::int64_t ci, std::int64_t ih,
                        std::int64_t iw) {
    return static_cast<std::size_t>(((n * c.c_in + ci) * c.h + ih) * c.w + iw);
}
inline std::size_t w_at(const ConvConfig& c, std::int64_t co, std::int64_t cl, std::int64_t i,
                        std::int64_t j) {
    return static_cast<std::size_t>(((co * (c.c_in / c.groups) + cl) * c.kh + i) * c.kw + j);
}
inline std::size_t y_at(const ConvConfig& c, std::int64_t n, std::int64_t co, std::int64_t oh,
                        std::int64_t ow) {
    return static_cast<std::size_t>(((n * c.c_out + co) * c.h_out() + oh) * c.w_out() + ow);
}

inline std::vector<double> conv(const std::vector<float>& x, const std::vector<float>& w,
                                const std::vector<float>* bias, const ConvConfig& c) {
    std::vector<double> y(static_cast<std::size_t>(c.n * c.c_out * c.h_out() * c.w_out()), 0.0);
    for_each_term(c, [&](std::int64_t n, std::int64_t co, std::int64_t oh, std::int64_t ow,
                         std::int64_t ci, std::int64_t cl, std::int64_t i, std::int64_t j,
                         std::int64_t ih, std::int64_t iw) {
        y[y_at(c, n, co, oh, ow)] +=
            static_cast<double>(x[x_at(c, n, ci, ih, iw)]) * w[w_at(c, co, cl, i, j)];
    });
    if (bias != nullptr) {
        for (std::size_t k = 0; k < y.size(); ++k) {
            const auto co = static_cast<std::size_t>((static_cast<std::int64_t>(k) /
                                                      (c.h_out() * c.w_out())) %
                                                     c.c_out);
            y[k] += (*bias)[co];
        }
    }
    return y;
}

inline std::vector<double> conv_backward_data(const std::vector<float>& gy,
                                              const std::vector<float>& w, const ConvConfig& c) {
    std::vector<double> gx(static_cast<std::size_t>(c.n * c.c_in * c.h * c.w), 0.0);
    for_each_term(c, [&](std::int64_t n, std::int64_t co, std::int64_t oh, std::int64_t ow,
                         std::int64_t ci, std::int64_t cl, std::int64_t i, std::int64_t j,
                         std::int64_t ih, std::int64_t iw) {
        gx[x_at(c, n, ci, ih, iw)] +=
            static_cast<double>(gy[y_at(c, n, co, oh, ow)]) * w[w_at(c, co, cl, i, j)];
    });
    return gx;
}

inline std::vector<double> conv_backward_weight(const std::vector<float>& gy,
                                                const std::vector<float>& x,
                                                const ConvConfig& c) {
    std::vector<double> gw(static_cast<std::size_t>(c.c_out * (c.c_in / c.groups) * c.kh * c.kw),
                           0.0);
    for_each_term(c, [&](std::int64_t n, std::int64_t co, std::int64_t oh, std::int64_t ow,
                         std::int64_t ci, std::int64_t cl, std::int64_t i, std::int64_t j,
                         std::int64_t ih, std::int64_t iw) {
        gw[w_at(c, co, cl, i, j)] +=
            static_cast<double>(gy[y_at(c, n, co, oh, ow)]) * x[x_at(c, n, ci, ih, iw)];
    });
    return gw;
}

} // namespace reference
