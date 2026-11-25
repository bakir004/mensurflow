// Reference segment reductions: for every segment, the list of its rows' values, reduced in
// double with TensorFlow's empty-segment values; and the gradients by their definitions.
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace reference {

enum class Segment { Sum, Max, Min, Prod };

inline std::vector<double> segment_reduce(const std::vector<float>& data,
                                          const std::vector<std::int64_t>& ids,
                                          std::int64_t segments, std::int64_t inner, Segment op) {
    std::vector<double> out;
    for (std::int64_t k = 0; k < segments; ++k) {
        for (std::int64_t c = 0; c < inner; ++c) {
            std::vector<double> values;
            for (std::size_t r = 0; r < ids.size(); ++r) {
                if (ids[r] == k) {
                    values.push_back(data[r * static_cast<std::size_t>(inner) +
                                          static_cast<std::size_t>(c)]);
                }
            }
            double v = 0.0;
            switch (op) {
            case Segment::Sum:
                for (double x : values) {
                    v += x;
                }
                break;
            case Segment::Prod:
                v = 1.0;
                for (double x : values) {
                    v *= x;
                }
                break;
            case Segment::Max:
                v = std::numeric_limits<float>::lowest();
                for (double x : values) {
                    if (std::isnan(x)) {
                        v = x;
                        break;
                    }
                    v = std::max(v, x);
                }
                break;
            case Segment::Min:
                v = std::numeric_limits<float>::max();
                for (double x : values) {
                    if (std::isnan(x)) {
                        v = x;
                        break;
                    }
                    v = std::min(v, x);
                }
                break;
            }
            out.push_back(v);
        }
    }
    return out;
}

// The gradient for upstream gradient g [segments, inner].
inline std::vector<double> segment_reduce_backward(const std::vector<float>& data,
                                                   const std::vector<std::int64_t>& ids,
                                                   std::int64_t segments, std::int64_t inner,
                                                   Segment op, const std::vector<float>& g) {
    const auto out = segment_reduce(data, ids, segments, inner, op);
    std::vector<double> grad(data.size(), 0.0);
    for (std::size_t r = 0; r < ids.size(); ++r) {
        for (std::int64_t c = 0; c < inner; ++c) {
            const std::size_t at = r * static_cast<std::size_t>(inner) + static_cast<std::size_t>(c);
            const std::size_t o = static_cast<std::size_t>(ids[r] * inner + c);
            const double x = data[at];
            if (op == Segment::Sum) {
                grad[at] = g[o];
            } else if (op == Segment::Prod) {
                double others = 1.0;
                for (std::size_t q = 0; q < ids.size(); ++q) {
                    if (q != r && ids[q] == ids[r]) {
                        others *= data[q * static_cast<std::size_t>(inner) +
                                       static_cast<std::size_t>(c)];
                    }
                }
                grad[at] = g[o] * others;
            } else {
                double ties = 0.0;
                for (std::size_t q = 0; q < ids.size(); ++q) {
                    const double v = data[q * static_cast<std::size_t>(inner) +
                                          static_cast<std::size_t>(c)];
                    if (ids[q] == ids[r] && v == out[o]) {
                        ties += 1.0;
                    }
                }
                grad[at] = x == out[o] ? g[o] / ties : 0.0;
            }
        }
    }
    return grad;
}

} // namespace reference
