#include "backends/cpu/ops/reduction/axis_reductions.hpp"

#include "backends/cpu/ops/reduction/axis_engine.hpp"
#include "backends/cpu/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace mensurflow::cpu {

namespace {

constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float nan = std::numeric_limits<float>::quiet_NaN();
constexpr std::int64_t lanes8 = 8;

// ---- Reduction objects (see axis_engine.hpp) ------------------------------------------------

struct SumSquares {
    using Acc = double;
    const float* x;
    Acc identity() const { return 0.0; }
    void add(Acc& a, std::int64_t k) const {
        const double v = x[k];
        a += v * v;
    }
    void merge(Acc& a, const Acc& b) const { a += b; }
};

struct SumAbs {
    using Acc = double;
    const float* x;
    Acc identity() const { return 0.0; }
    void add(Acc& a, std::int64_t k) const { a += std::abs(static_cast<double>(x[k])); }
    void merge(Acc& a, const Acc& b) const { a += b; }
};

struct SumPow {
    using Acc = double;
    const float* x;
    double p;
    Acc identity() const { return 0.0; }
    void add(Acc& a, std::int64_t k) const { a += std::pow(std::abs(static_cast<double>(x[k])), p); }
    void merge(Acc& a, const Acc& b) const { a += b; }
};

// max |x|; a NaN sticks.
struct MaxAbs {
    using Acc = float;
    const float* x;
    Acc identity() const { return 0.0f; }
    static void take(Acc& a, float v) {
        if (!std::isnan(a) && !(v <= a)) {
            a = v;
        }
    }
    void add(Acc& a, std::int64_t k) const { take(a, std::abs(x[k])); }
    void merge(Acc& a, const Acc& b) const { take(a, b); }
};

// How many elements have |x| equal to the line's norm (for the p = inf gradient).
struct CountMaxAbs {
    using Acc = std::int64_t;
    const float* x;
    const float* norm;
    std::int64_t inner;
    std::int64_t width;
    Acc identity() const { return 0; }
    void add(Acc& a, std::int64_t k) const {
        const std::int64_t position = (k / (width * inner)) * inner + k % inner;
        a += std::abs(x[k]) == norm[position] ? 1 : 0;
    }
    void merge(Acc& a, const Acc& b) const { a += b; }
};

struct Dot {
    using Acc = double;
    const float* x;
    const float* y;
    Acc identity() const { return 0.0; }
    void add(Acc& a, std::int64_t k) const {
        a += static_cast<double>(x[k]) * static_cast<double>(y[k]);
    }
    void merge(Acc& a, const Acc& b) const { a += b; }
};

template <class T, bool Any> struct Truth {
    using Acc = std::uint8_t;
    const T* x;
    Acc identity() const { return Any ? 0 : 1; }
    void add(Acc& a, std::int64_t k) const {
        const std::uint8_t nonzero = x[k] != T{0} ? 1 : 0; // NaN != 0
        a = Any ? (a | nonzero) : (a & nonzero);
    }
    void merge(Acc& a, const Acc& b) const { a = Any ? (a | b) : (a & b); }
};

// Log-sum-exp state: the largest value m and sum exp(x - m) in double; a NaN sticks.
struct LseAcc {
    float m = -inf;
    double s = 0.0;
    bool nan = false;
};

// Rows per float partial sum of exponentials before it is added into double (each term is at most
// 1, so a float sum of 1024 of them keeps about 7 digits).
constexpr std::int64_t lse_flush = 1024;

struct LogSumExp {
    using Acc = LseAcc;
    const float* x;
    Acc identity() const { return {}; }

    // Two passes over a block: the maximum (and whether there is a NaN), then the exponentials,
    // which vectorize (MSVC and GCC call a vector exp) because the maximum is fixed.
    void block(std::int64_t start, std::int64_t inner, std::int64_t count, std::int64_t n,
               Acc* acc) const {
        if (inner == 1) {
            acc[0] = line(x + start, count);
            return;
        }
        float m[256];
        float shift[256];
        float partial[256];
        double total[256];
        bool bad[256];
        for (std::int64_t j = 0; j < n; ++j) {
            m[j] = -inf;
            bad[j] = false;
            partial[j] = 0.0f;
            total[j] = 0.0;
        }
        for (std::int64_t r = 0; r < count; ++r) {
            const float* row = x + start + r * inner;
            for (std::int64_t j = 0; j < n; ++j) {
                const float v = row[j];
                m[j] = v > m[j] ? v : m[j];
                bad[j] = bad[j] || v != v;
            }
        }
        for (std::int64_t j = 0; j < n; ++j) {
            shift[j] = std::isinf(m[j]) ? 0.0f : m[j];
        }
        for (std::int64_t r = 0; r < count; ++r) {
            const float* row = x + start + r * inner;
            for (std::int64_t j = 0; j < n; ++j) {
                partial[j] += std::exp(row[j] - shift[j]);
            }
            if ((r + 1) % lse_flush == 0) {
                for (std::int64_t j = 0; j < n; ++j) {
                    total[j] += partial[j];
                    partial[j] = 0.0f;
                }
            }
        }
        for (std::int64_t j = 0; j < n; ++j) {
            acc[j] = finish_block(m[j], total[j] + partial[j], bad[j]);
        }
    }

    static Acc finish_block(float m, double s, bool bad) {
        Acc a;
        a.m = m;
        a.nan = bad;
        // A line of -inf contributes nothing; +inf decides the result on its own.
        a.s = m == -inf ? 0.0 : (m == inf ? 1.0 : s);
        return a;
    }

    // A contiguous line: 8 lanes for the maximum, 8 float lanes of exponentials flushed into double.
    Acc line(const float* p, std::int64_t count) const {
        float lane_max[lanes8];
        bool bad = false;
        for (float& v : lane_max) {
            v = -inf;
        }
        std::int64_t r = 0;
        for (; r + lanes8 <= count; r += lanes8) {
            for (std::int64_t l = 0; l < lanes8; ++l) {
                const float v = p[r + l];
                lane_max[l] = v > lane_max[l] ? v : lane_max[l];
                bad = bad || v != v;
            }
        }
        float m = -inf;
        for (; r < count; ++r) {
            m = p[r] > m ? p[r] : m;
            bad = bad || p[r] != p[r];
        }
        for (float v : lane_max) {
            m = v > m ? v : m;
        }
        const float shift = std::isinf(m) ? 0.0f : m;
        double total = 0.0;
        for (std::int64_t b = 0; b < count; b += lse_flush) {
            const std::int64_t e = std::min(count, b + lse_flush);
            float lane[lanes8] = {0, 0, 0, 0, 0, 0, 0, 0};
            std::int64_t k = b;
            for (; k + lanes8 <= e; k += lanes8) {
                for (std::int64_t l = 0; l < lanes8; ++l) {
                    lane[l] += std::exp(p[k + l] - shift);
                }
            }
            for (std::int64_t l = 0; k < e; ++k, ++l) {
                lane[l] += std::exp(p[k] - shift);
            }
            total += ((static_cast<double>(lane[0]) + lane[1]) + (static_cast<double>(lane[2]) + lane[3])) +
                     ((static_cast<double>(lane[4]) + lane[5]) + (static_cast<double>(lane[6]) + lane[7]));
        }
        return finish_block(m, total, bad);
    }

    void add(Acc& a, std::int64_t k) const {
        const float v = x[k];
        if (v > a.m) {
            a.s = a.s * std::exp(static_cast<double>(a.m) - v) + 1.0;
            a.m = v;
        } else if (v == a.m) {
            a.s += 1.0;
        } else if (v < a.m) {
            a.s += std::exp(v - a.m);
        } else {
            a.nan = true;
        }
    }
    void merge(Acc& a, const Acc& b) const {
        a.nan = a.nan || b.nan;
        if (b.m > a.m) {
            a.s = a.s * std::exp(static_cast<double>(a.m) - b.m) + b.s;
            a.m = b.m;
        } else if (b.m == a.m) {
            a.s += b.s;
        } else {
            a.s += b.s * std::exp(static_cast<double>(b.m) - a.m);
        }
    }
    static float finish(const Acc& a) {
        if (a.nan) {
            return nan;
        }
        if (std::isinf(a.m)) {
            return a.m;
        }
        return static_cast<float>(static_cast<double>(a.m) + std::log(a.s));
    }
};

// ---- Norms ---------------------------------------------------------------------------------

void norm_impl(bool parallel, const float* x, float* out, const AxisDims& d, double p) {
    auto as_float = [out](std::int64_t position, double v) {
        out[position] = static_cast<float>(v);
    };
    if (p == 1.0) {
        axis::reduce(parallel, SumAbs{x}, d, as_float);
    } else if (p == 2.0) {
        axis::reduce(parallel, SumSquares{x}, d,
                     [out](std::int64_t position, double v) {
                         out[position] = static_cast<float>(std::sqrt(v));
                     });
    } else if (std::isinf(p)) {
        axis::reduce(parallel, MaxAbs{x}, d,
                     [out](std::int64_t position, float v) { out[position] = v; });
    } else {
        const double inverse = 1.0 / p;
        axis::reduce(parallel, SumPow{x, p}, d, [out, inverse](std::int64_t position, double v) {
            out[position] = static_cast<float>(std::pow(v, inverse));
        });
    }
}

double sign(double v) { return v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0); }

// d norm / d x for one element, given the line's norm n (and, for p = inf, the number of elements
// that reach it).
double norm_derivative(double v, double n, double p, std::int64_t ties) {
    if (p == 1.0) {
        return sign(v);
    }
    if (std::isinf(p)) {
        return std::abs(v) == n && ties > 0 ? sign(v) / static_cast<double>(ties) : 0.0;
    }
    if (n == 0.0 || v == 0.0) {
        return 0.0;
    }
    if (p == 2.0) {
        return v / n;
    }
    return sign(v) * std::pow(std::abs(v) / n, p - 1.0);
}

// For p = inf, the number of elements per position that reach the norm; empty otherwise.
std::vector<std::int64_t> norm_ties(bool parallel, const float* x, const float* norm,
                                    const AxisDims& d, double p) {
    std::vector<std::int64_t> ties;
    if (std::isinf(p)) {
        ties.resize(static_cast<std::size_t>(d.outer * d.inner));
        axis::reduce(parallel, CountMaxAbs{x, norm, d.inner, d.width}, d,
                     [&ties](std::int64_t position, std::int64_t count) {
                         ties[static_cast<std::size_t>(position)] = count;
                     });
    }
    return ties;
}

void norm_backward_impl(bool parallel, const float* x, const float* norm, const float* grad,
                        float* grad_x, const AxisDims& d, double p) {
    const std::vector<std::int64_t> ties = norm_ties(parallel, x, norm, d, p);
    axis::map_elements(parallel, d, [&](std::int64_t o, std::int64_t r0, std::int64_t r1) {
        for (std::int64_t r = r0; r < r1; ++r) {
            const std::int64_t row = (o * d.width + r) * d.inner;
            for (std::int64_t i = 0; i < d.inner; ++i) {
                const std::int64_t position = o * d.inner + i;
                const std::int64_t t = ties.empty() ? 0 : ties[static_cast<std::size_t>(position)];
                grad_x[row + i] =
                    static_cast<float>(static_cast<double>(grad[position]) *
                                       norm_derivative(x[row + i], norm[position], p, t));
            }
        }
    });
}

void normalize_impl(bool parallel, const float* x, float* y, const AxisDims& d, double p,
                    double eps) {
    std::vector<float> norm(static_cast<std::size_t>(d.outer * d.inner));
    norm_impl(parallel, x, norm.data(), d, p);
    const float floor = static_cast<float>(eps);
    // The divisor max(norm, eps); std::max would drop a NaN norm, this keeps it.
    for (float& n : norm) {
        n = n > floor || std::isnan(n) ? n : floor;
    }
    axis::map_elements(parallel, d, [&](std::int64_t o, std::int64_t r0, std::int64_t r1) {
        const float* s = norm.data() + o * d.inner;
        if (d.inner == 1) {
            const float divisor = s[0];
            const std::int64_t base = o * d.width;
            for (std::int64_t r = r0; r < r1; ++r) {
                y[base + r] = x[base + r] / divisor;
            }
            return;
        }
        for (std::int64_t r = r0; r < r1; ++r) {
            const std::int64_t row = (o * d.width + r) * d.inner;
            for (std::int64_t i = 0; i < d.inner; ++i) {
                y[row + i] = x[row + i] / s[i];
            }
        }
    });
}

void normalize_backward_impl(bool parallel, const float* x, const float* grad, float* grad_x,
                             const AxisDims& d, double p, double eps) {
    const auto positions = static_cast<std::size_t>(d.outer * d.inner);
    std::vector<float> norm(positions);
    norm_impl(parallel, x, norm.data(), d, p);
    std::vector<double> dot(positions);
    axis::reduce(parallel, Dot{grad, x}, d,
                 [&dot](std::int64_t position, double v) {
                     dot[static_cast<std::size_t>(position)] = v;
                 });
    const std::vector<std::int64_t> ties = norm_ties(parallel, x, norm.data(), d, p);
    axis::map_elements(parallel, d, [&](std::int64_t o, std::int64_t r0, std::int64_t r1) {
        for (std::int64_t r = r0; r < r1; ++r) {
            const std::int64_t row = (o * d.width + r) * d.inner;
            for (std::int64_t i = 0; i < d.inner; ++i) {
                const auto position = static_cast<std::size_t>(o * d.inner + i);
                const double n = norm[position];
                const double g = grad[row + i];
                double value;
                if (n > eps) {
                    const std::int64_t t = ties.empty() ? 0 : ties[position];
                    value = g / n - dot[position] / (n * n) * norm_derivative(x[row + i], n, p, t);
                } else if (std::isnan(n)) {
                    value = nan;
                } else {
                    value = g / eps;
                }
                grad_x[row + i] = static_cast<float>(value);
            }
        }
    });
}

// ---- Cumulative sums -----------------------------------------------------------------------

// A contiguous run x[0 .. count) scanned from `carry` (updated): out[r] = carry + the sum up to r.
// Eight elements at a time: their own prefix sums first (independent of the carry, so they overlap
// with the previous group), then the carry added; the carry chain has one add per eight elements.
// reverse = true scans from the end (suffix sums).
void scan_line(const float* x, float* out, std::int64_t count, bool reverse, double& carry) {
    if (!reverse) {
        std::int64_t r = 0;
        for (; r + 8 <= count; r += 8) {
            double p[8];
            p[0] = x[r];
            for (int k = 1; k < 8; ++k) {
                p[k] = p[k - 1] + x[r + k];
            }
            for (int k = 0; k < 8; ++k) {
                out[r + k] = static_cast<float>(carry + p[k]);
            }
            carry += p[7];
        }
        for (; r < count; ++r) {
            carry += x[r];
            out[r] = static_cast<float>(carry);
        }
        return;
    }
    std::int64_t r = count;
    for (; r - 8 >= 0; r -= 8) {
        double p[8];
        p[0] = x[r - 1];
        for (int k = 1; k < 8; ++k) {
            p[k] = p[k - 1] + x[r - 1 - k];
        }
        for (int k = 0; k < 8; ++k) {
            out[r - 1 - k] = static_cast<float>(carry + p[k]);
        }
        carry += p[7];
    }
    for (; r > 0; --r) {
        carry += x[r - 1];
        out[r - 1] = static_cast<float>(carry);
    }
}

// Prefix (or, reversed, suffix) sums of rows [r0, r1) for positions i0 .. i0 + n of line o,
// starting from carry[j] (updated in place).
void scan_rows(const float* x, float* out, const AxisDims& d, std::int64_t o, std::int64_t i0,
               std::int64_t n, std::int64_t r0, std::int64_t r1, bool reverse, double* carry) {
    if (d.inner == 1) {
        const std::int64_t base = o * d.width + r0;
        scan_line(x + base, out + base, r1 - r0, reverse, carry[0]);
        return;
    }
    for (std::int64_t step = 0; step < r1 - r0; ++step) {
        const std::int64_t r = reverse ? r1 - 1 - step : r0 + step;
        const std::int64_t row = (o * d.width + r) * d.inner + i0;
        for (std::int64_t j = 0; j < n; ++j) {
            carry[j] += x[row + j];
            out[row + j] = static_cast<float>(carry[j]);
        }
    }
}

void cumsum_items(const float* x, float* out, const AxisDims& d, bool reverse, std::int64_t b,
                  std::int64_t e) {
    const std::int64_t chunks = axis::chunk_count(d);
    std::vector<double> carry(static_cast<std::size_t>(axis::chunk_length(d)));
    for (std::int64_t item = b; item < e; ++item) {
        const std::int64_t o = item / chunks;
        const std::int64_t i0 = (item % chunks) * axis::strided_chunk;
        const std::int64_t n = std::min(axis::strided_chunk, d.inner - i0);
        std::fill(carry.begin(), carry.begin() + n, 0.0);
        scan_rows(x, out, d, o, i0, n, 0, d.width, reverse, carry.data());
    }
}

} // namespace

// ---- Public kernels ------------------------------------------------------------------------

void sum_of_squares_f32_sequential(const float* x, float* out, AxisDims d) {
    axis::reduce(false, SumSquares{x}, d,
                 [out](std::int64_t position, double v) { out[position] = static_cast<float>(v); });
}

void sum_of_squares_f32_parallel(const float* x, float* out, AxisDims d) {
    axis::reduce(true, SumSquares{x}, d,
                 [out](std::int64_t position, double v) { out[position] = static_cast<float>(v); });
}

namespace {
template <class T, bool Any>
void truth(bool parallel, const T* x, std::uint8_t* out, const AxisDims& d) {
    axis::reduce(parallel, Truth<T, Any>{x}, d,
                 [out](std::int64_t position, std::uint8_t v) { out[position] = v; });
}
} // namespace

void any_f32_sequential(const float* x, std::uint8_t* out, AxisDims d) {
    truth<float, true>(false, x, out, d);
}
void any_f32_parallel(const float* x, std::uint8_t* out, AxisDims d) {
    truth<float, true>(true, x, out, d);
}
void all_f32_sequential(const float* x, std::uint8_t* out, AxisDims d) {
    truth<float, false>(false, x, out, d);
}
void all_f32_parallel(const float* x, std::uint8_t* out, AxisDims d) {
    truth<float, false>(true, x, out, d);
}
void any_u8_sequential(const std::uint8_t* x, std::uint8_t* out, AxisDims d) {
    truth<std::uint8_t, true>(false, x, out, d);
}
void any_u8_parallel(const std::uint8_t* x, std::uint8_t* out, AxisDims d) {
    truth<std::uint8_t, true>(true, x, out, d);
}
void all_u8_sequential(const std::uint8_t* x, std::uint8_t* out, AxisDims d) {
    truth<std::uint8_t, false>(false, x, out, d);
}
void all_u8_parallel(const std::uint8_t* x, std::uint8_t* out, AxisDims d) {
    truth<std::uint8_t, false>(true, x, out, d);
}

void logsumexp_f32_sequential(const float* x, float* out, AxisDims d) {
    axis::reduce(false, LogSumExp{x}, d, [out](std::int64_t position, const LseAcc& a) {
        out[position] = LogSumExp::finish(a);
    });
}

void logsumexp_f32_parallel(const float* x, float* out, AxisDims d) {
    axis::reduce(true, LogSumExp{x}, d, [out](std::int64_t position, const LseAcc& a) {
        out[position] = LogSumExp::finish(a);
    });
}

namespace {
void logsumexp_backward_impl(bool parallel, const float* x, const float* lse, const float* grad,
                             float* grad_x, const AxisDims& d) {
    axis::map_elements(parallel, d, [&](std::int64_t o, std::int64_t r0, std::int64_t r1) {
        const float* l = lse + o * d.inner;
        const float* g = grad + o * d.inner;
        if (d.inner == 1) {
            const std::int64_t base = o * d.width;
            const float shift = l[0];
            const float scale = shift == -inf ? 0.0f : g[0];
            const float safe_shift = shift == -inf ? 0.0f : shift;
            for (std::int64_t r = r0; r < r1; ++r) {
                grad_x[base + r] = scale * std::exp(x[base + r] - safe_shift);
            }
            return;
        }
        for (std::int64_t r = r0; r < r1; ++r) {
            const std::int64_t row = (o * d.width + r) * d.inner;
            for (std::int64_t i = 0; i < d.inner; ++i) {
                grad_x[row + i] = l[i] == -inf ? 0.0f : g[i] * std::exp(x[row + i] - l[i]);
            }
        }
    });
}
} // namespace

void logsumexp_backward_f32_sequential(const float* x, const float* lse, const float* grad,
                                       float* grad_x, AxisDims d) {
    logsumexp_backward_impl(false, x, lse, grad, grad_x, d);
}

void logsumexp_backward_f32_parallel(const float* x, const float* lse, const float* grad,
                                     float* grad_x, AxisDims d) {
    logsumexp_backward_impl(true, x, lse, grad, grad_x, d);
}

void cumsum_f32_sequential(const float* x, float* out, AxisDims d, bool reverse) {
    cumsum_items(x, out, d, reverse, 0, d.outer * axis::chunk_count(d));
}

void cumsum_f32_parallel(const float* x, float* out, AxisDims d, bool reverse) {
    if (d.outer * d.inner == 0 || d.width == 0) {
        return;
    }
    const std::int64_t chunks = axis::chunk_count(d);
    const std::int64_t len = axis::chunk_length(d);
    const std::int64_t items = d.outer * chunks;
    if (!splits_axis(d)) {
        const std::int64_t grain = grain_for(axis::min_piece_elements, d.width * len);
        parallel_for(items, grain, [&](std::int64_t b, std::int64_t e) {
            cumsum_items(x, out, d, reverse, b, e);
        });
        return;
    }
    // Few items and a long axis: the sum of every block of rows first, then each block scanned from
    // the sum of the blocks before it (after it, reversed).
    const std::int64_t rows = axis::block_rows(d);
    const std::int64_t blocks = (d.width + rows - 1) / rows;
    auto unit_at = [&](std::int64_t unit, std::int64_t& o, std::int64_t& i0, std::int64_t& n,
                       std::int64_t& r0, std::int64_t& r1) {
        const std::int64_t item = unit / blocks;
        o = item / chunks;
        i0 = (item % chunks) * axis::strided_chunk;
        n = std::min(axis::strided_chunk, d.inner - i0);
        r0 = (unit % blocks) * rows;
        r1 = std::min(d.width, r0 + rows);
    };
    std::vector<double> block_sum(static_cast<std::size_t>(items * blocks * len), 0.0);
    parallel_for(items * blocks, 1, [&](std::int64_t b, std::int64_t e) {
        for (std::int64_t unit = b; unit < e; ++unit) {
            std::int64_t o, i0, n, r0, r1;
            unit_at(unit, o, i0, n, r0, r1);
            double* sum = block_sum.data() + unit * len;
            for (std::int64_t r = r0; r < r1; ++r) {
                const float* row = x + (o * d.width + r) * d.inner + i0;
                for (std::int64_t j = 0; j < n; ++j) {
                    sum[j] += row[j];
                }
            }
        }
    });
    // Exclusive prefix (or suffix) of the block sums, in block order.
    std::vector<double> carry_in(block_sum.size(), 0.0);
    for (std::int64_t item = 0; item < items; ++item) {
        for (std::int64_t j = 0; j < len; ++j) {
            double running = 0.0;
            for (std::int64_t step = 0; step < blocks; ++step) {
                const std::int64_t blk = reverse ? blocks - 1 - step : step;
                const auto at = static_cast<std::size_t>((item * blocks + blk) * len + j);
                carry_in[at] = running;
                running += block_sum[at];
            }
        }
    }
    parallel_for(items * blocks, 1, [&](std::int64_t b, std::int64_t e) {
        for (std::int64_t unit = b; unit < e; ++unit) {
            std::int64_t o, i0, n, r0, r1;
            unit_at(unit, o, i0, n, r0, r1);
            scan_rows(x, out, d, o, i0, n, r0, r1, reverse, carry_in.data() + unit * len);
        }
    });
}

void norm_f32_sequential(const float* x, float* out, AxisDims d, double p) {
    norm_impl(false, x, out, d, p);
}

void norm_f32_parallel(const float* x, float* out, AxisDims d, double p) {
    norm_impl(true, x, out, d, p);
}

void norm_backward_f32_sequential(const float* x, const float* norm, const float* grad,
                                  float* grad_x, AxisDims d, double p) {
    norm_backward_impl(false, x, norm, grad, grad_x, d, p);
}

void norm_backward_f32_parallel(const float* x, const float* norm, const float* grad,
                                float* grad_x, AxisDims d, double p) {
    norm_backward_impl(true, x, norm, grad, grad_x, d, p);
}

void normalize_f32_sequential(const float* x, float* y, AxisDims d, double p, double eps) {
    normalize_impl(false, x, y, d, p, eps);
}

void normalize_f32_parallel(const float* x, float* y, AxisDims d, double p, double eps) {
    normalize_impl(true, x, y, d, p, eps);
}

void normalize_backward_f32_sequential(const float* x, const float* grad, float* grad_x,
                                       AxisDims d, double p, double eps) {
    normalize_backward_impl(false, x, grad, grad_x, d, p, eps);
}

void normalize_backward_f32_parallel(const float* x, const float* grad, float* grad_x, AxisDims d,
                                     double p, double eps) {
    normalize_backward_impl(true, x, grad, grad_x, d, p, eps);
}

} // namespace mensurflow::cpu
