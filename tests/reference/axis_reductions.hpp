// Naive double-precision references for sum_of_squares, any, all, logsumexp, cumsum, norm and
// normalize along one axis of a row-major tensor (outer, width, inner as in the CPU kernels), and
// for their gradients. Written for clarity: straight loops, two passes where a formula needs them.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace reference {

struct Dims {
    std::int64_t outer = 1, width = 0, inner = 1;
};

inline Dims dims(const std::vector<std::int64_t>& shape, int axis) {
    Dims d;
    d.width = shape[static_cast<std::size_t>(axis)];
    for (int k = 0; k < axis; ++k) {
        d.outer *= shape[static_cast<std::size_t>(k)];
    }
    for (std::size_t k = static_cast<std::size_t>(axis) + 1; k < shape.size(); ++k) {
        d.inner *= shape[k];
    }
    return d;
}

inline std::size_t at(const Dims& d, std::int64_t o, std::int64_t r, std::int64_t i) {
    return static_cast<std::size_t>((o * d.width + r) * d.inner + i);
}

// f(line) for every line (o, i), the line being the axis values in order.
template <typename F>
std::vector<double> per_line(const std::vector<float>& x, const Dims& d, F f) {
    std::vector<double> out;
    std::vector<double> line(static_cast<std::size_t>(d.width));
    for (std::int64_t o = 0; o < d.outer; ++o) {
        for (std::int64_t i = 0; i < d.inner; ++i) {
            for (std::int64_t r = 0; r < d.width; ++r) {
                line[static_cast<std::size_t>(r)] = x[at(d, o, r, i)];
            }
            out.push_back(f(line));
        }
    }
    return out;
}

inline std::vector<double> sum_of_squares(const std::vector<float>& x, const Dims& d) {
    return per_line(x, d, [](const std::vector<double>& line) {
        double s = 0.0;
        for (double v : line) {
            s += v * v;
        }
        return s;
    });
}

inline std::vector<double> any(const std::vector<float>& x, const Dims& d) {
    return per_line(x, d, [](const std::vector<double>& line) {
        for (double v : line) {
            if (v != 0.0) { // NaN != 0
                return 1.0;
            }
        }
        return 0.0;
    });
}

inline std::vector<double> all(const std::vector<float>& x, const Dims& d) {
    return per_line(x, d, [](const std::vector<double>& line) {
        for (double v : line) {
            if (v == 0.0) {
                return 0.0;
            }
        }
        return 1.0;
    });
}

// Two passes: the maximum, then the sum of exponentials.
inline std::vector<double> logsumexp(const std::vector<float>& x, const Dims& d) {
    return per_line(x, d, [](const std::vector<double>& line) {
        double m = -std::numeric_limits<double>::infinity();
        for (double v : line) {
            if (std::isnan(v)) {
                return v;
            }
            m = std::max(m, v);
        }
        if (std::isinf(m)) {
            return m;
        }
        double s = 0.0;
        for (double v : line) {
            s += std::exp(v - m);
        }
        return m + std::log(s);
    });
}

inline std::vector<double> logsumexp_backward(const std::vector<float>& x, const Dims& d,
                                              const std::vector<float>& grad) {
    const std::vector<double> lse = logsumexp(x, d);
    std::vector<double> out(x.size());
    for (std::int64_t o = 0; o < d.outer; ++o) {
        for (std::int64_t i = 0; i < d.inner; ++i) {
            const auto p = static_cast<std::size_t>(o * d.inner + i);
            for (std::int64_t r = 0; r < d.width; ++r) {
                out[at(d, o, r, i)] = grad[p] * std::exp(x[at(d, o, r, i)] - lse[p]);
            }
        }
    }
    return out;
}

inline std::vector<double> cumsum(const std::vector<float>& x, const Dims& d, bool reverse) {
    std::vector<double> out(x.size());
    for (std::int64_t o = 0; o < d.outer; ++o) {
        for (std::int64_t i = 0; i < d.inner; ++i) {
            double s = 0.0;
            for (std::int64_t step = 0; step < d.width; ++step) {
                const std::int64_t r = reverse ? d.width - 1 - step : step;
                s += x[at(d, o, r, i)];
                out[at(d, o, r, i)] = s;
            }
        }
    }
    return out;
}

inline double line_norm(const std::vector<double>& line, double p) {
    if (std::isinf(p)) {
        double m = 0.0;
        for (double v : line) {
            if (std::isnan(v)) {
                return v;
            }
            m = std::max(m, std::abs(v));
        }
        return m;
    }
    double s = 0.0;
    for (double v : line) {
        s += std::pow(std::abs(v), p);
    }
    return std::pow(s, 1.0 / p);
}

inline std::vector<double> norm(const std::vector<float>& x, const Dims& d, double p) {
    return per_line(x, d, [p](const std::vector<double>& line) { return line_norm(line, p); });
}

inline double sign(double v) { return v > 0 ? 1.0 : (v < 0 ? -1.0 : 0.0); }

// d norm / d x_r for one line.
inline std::vector<double> norm_derivative(const std::vector<double>& line, double p) {
    const double n = line_norm(line, p);
    std::vector<double> g(line.size(), 0.0);
    if (std::isinf(p)) {
        double ties = 0.0;
        for (double v : line) {
            ties += std::abs(v) == n ? 1.0 : 0.0;
        }
        for (std::size_t r = 0; r < line.size(); ++r) {
            g[r] = std::abs(line[r]) == n ? sign(line[r]) / ties : 0.0;
        }
        return g;
    }
    for (std::size_t r = 0; r < line.size(); ++r) {
        if (p == 1.0) {
            g[r] = sign(line[r]);
        } else if (n != 0.0 && line[r] != 0.0) {
            g[r] = sign(line[r]) * std::pow(std::abs(line[r]) / n, p - 1.0);
        }
    }
    return g;
}

inline std::vector<double> norm_backward(const std::vector<float>& x, const Dims& d, double p,
                                         const std::vector<float>& grad) {
    std::vector<double> out(x.size());
    std::vector<double> line(static_cast<std::size_t>(d.width));
    for (std::int64_t o = 0; o < d.outer; ++o) {
        for (std::int64_t i = 0; i < d.inner; ++i) {
            for (std::int64_t r = 0; r < d.width; ++r) {
                line[static_cast<std::size_t>(r)] = x[at(d, o, r, i)];
            }
            const auto g = norm_derivative(line, p);
            for (std::int64_t r = 0; r < d.width; ++r) {
                out[at(d, o, r, i)] =
                    grad[static_cast<std::size_t>(o * d.inner + i)] * g[static_cast<std::size_t>(r)];
            }
        }
    }
    return out;
}

inline std::vector<double> normalize(const std::vector<float>& x, const Dims& d, double p,
                                     double eps) {
    std::vector<double> out(x.size());
    std::vector<double> line(static_cast<std::size_t>(d.width));
    for (std::int64_t o = 0; o < d.outer; ++o) {
        for (std::int64_t i = 0; i < d.inner; ++i) {
            for (std::int64_t r = 0; r < d.width; ++r) {
                line[static_cast<std::size_t>(r)] = x[at(d, o, r, i)];
            }
            const double s = std::max(line_norm(line, p), eps);
            for (std::int64_t r = 0; r < d.width; ++r) {
                out[at(d, o, r, i)] = line[static_cast<std::size_t>(r)] / s;
            }
        }
    }
    return out;
}

inline std::vector<double> normalize_backward(const std::vector<float>& x, const Dims& d,
                                              double p, double eps,
                                              const std::vector<float>& grad) {
    std::vector<double> out(x.size());
    std::vector<double> line(static_cast<std::size_t>(d.width));
    for (std::int64_t o = 0; o < d.outer; ++o) {
        for (std::int64_t i = 0; i < d.inner; ++i) {
            double dot = 0.0;
            for (std::int64_t r = 0; r < d.width; ++r) {
                line[static_cast<std::size_t>(r)] = x[at(d, o, r, i)];
                dot += static_cast<double>(grad[at(d, o, r, i)]) * x[at(d, o, r, i)];
            }
            const double n = line_norm(line, p);
            const auto dn = norm_derivative(line, p);
            for (std::int64_t r = 0; r < d.width; ++r) {
                const double g = grad[at(d, o, r, i)];
                out[at(d, o, r, i)] =
                    n > eps ? g / n - dot / (n * n) * dn[static_cast<std::size_t>(r)] : g / eps;
            }
        }
    }
    return out;
}

} // namespace reference
