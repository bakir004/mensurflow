// Reference stable sort along one axis: std::stable_sort of positions with the documented order
// (ascending: NaN last; descending: NaN first; -0 == +0).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace reference {

struct SortLines {
    std::vector<float> values;
    std::vector<std::int64_t> indices;
};

// x[outer, width, inner] sorted along the middle axis.
inline SortLines sort(const std::vector<float>& x, std::int64_t outer, std::int64_t width,
                      std::int64_t inner, bool descending) {
    SortLines out{std::vector<float>(x.size()), std::vector<std::int64_t>(x.size())};
    std::vector<std::int64_t> order(static_cast<std::size_t>(width));
    for (std::int64_t o = 0; o < outer; ++o) {
        for (std::int64_t i = 0; i < inner; ++i) {
            auto value = [&](std::int64_t r) {
                return x[static_cast<std::size_t>((o * width + r) * inner + i)];
            };
            std::iota(order.begin(), order.end(), std::int64_t{0});
            std::stable_sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
                const float va = value(a);
                const float vb = value(b);
                if (descending) {
                    if (std::isnan(va) || std::isnan(vb)) {
                        return std::isnan(va) && !std::isnan(vb);
                    }
                    return va > vb;
                }
                if (std::isnan(va) || std::isnan(vb)) {
                    return !std::isnan(va) && std::isnan(vb);
                }
                return va < vb;
            });
            for (std::int64_t r = 0; r < width; ++r) {
                const auto k = static_cast<std::size_t>((o * width + r) * inner + i);
                out.values[k] = value(order[static_cast<std::size_t>(r)]);
                out.indices[k] = order[static_cast<std::size_t>(r)];
            }
        }
    }
    return out;
}

} // namespace reference
