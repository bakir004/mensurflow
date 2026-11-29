// Naive references for the shape, indexing and scatter ops: element by element through full
// multi-indices, slow and obviously correct, sharing nothing with the kernels. Copies are compared
// bit for bit. Accumulations add in float in the documented order (index order), which is also the
// kernels' order, so they too are compared bit for bit; sum_to_shape and group_norm sum in double
// and are compared with a tolerance.
#pragma once

#include "reference/movement.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace reference {

using Floats = std::vector<float>;

inline std::size_t at(const Dims& index, const Dims& shape) {
    return static_cast<std::size_t>(ravel(index, shape));
}

// ---- copies ------------------------------------------------------------------------------------

inline Floats flip(const Floats& x, const Dims& shape, const std::vector<int>& dims) {
    Floats out(x.size());
    for (std::int64_t flat = 0; flat < count(shape); ++flat) {
        Dims index = unravel(flat, shape);
        for (int d : dims) {
            const auto du = static_cast<std::size_t>(d);
            index[du] = shape[du] - 1 - index[du];
        }
        out[static_cast<std::size_t>(flat)] = x[at(index, shape)];
    }
    return out;
}

// Element i of each rolled dimension moves to (i + shift) mod size.
inline Floats roll(const Floats& x, const Dims& shape, const Dims& shifts,
                   const std::vector<int>& dims) {
    Floats out(x.size());
    for (std::int64_t flat = 0; flat < count(shape); ++flat) {
        Dims target = unravel(flat, shape);
        for (std::size_t k = 0; k < dims.size(); ++k) {
            const auto du = static_cast<std::size_t>(dims[k]);
            target[du] = ((target[du] + shifts[k]) % shape[du] + shape[du]) % shape[du];
        }
        out[at(target, shape)] = x[static_cast<std::size_t>(flat)];
    }
    return out;
}

inline Floats repeat(const Floats& x, const Dims& shape, const Dims& repeats) {
    Dims in_shape(repeats.size() - shape.size(), 1);
    in_shape.insert(in_shape.end(), shape.begin(), shape.end());
    Dims out_shape(repeats.size());
    for (std::size_t d = 0; d < repeats.size(); ++d) {
        out_shape[d] = in_shape[d] * repeats[d];
    }
    Floats out(static_cast<std::size_t>(count(out_shape)));
    for (std::int64_t flat = 0; flat < count(out_shape); ++flat) {
        Dims index = unravel(flat, out_shape);
        for (std::size_t d = 0; d < index.size(); ++d) {
            index[d] %= in_shape[d];
        }
        out[static_cast<std::size_t>(flat)] = x[at(index, in_shape)];
    }
    return out;
}

// Reflect (mirror without repeating the edge) or replicate (clamp) padding.
inline Floats pad_mode(const Floats& x, const Dims& shape, const Dims& before, const Dims& after,
                       bool reflect) {
    Dims out_shape(shape.size());
    for (std::size_t d = 0; d < shape.size(); ++d) {
        out_shape[d] = shape[d] + before[d] + after[d];
    }
    Floats out(static_cast<std::size_t>(count(out_shape)));
    for (std::int64_t flat = 0; flat < count(out_shape); ++flat) {
        Dims index = unravel(flat, out_shape);
        for (std::size_t d = 0; d < index.size(); ++d) {
            std::int64_t i = index[d] - before[d];
            if (reflect) {
                while (i < 0 || i >= shape[d]) { // one reflection suffices for valid padding
                    i = i < 0 ? -i : 2 * (shape[d] - 1) - i;
                }
            } else {
                i = std::min(std::max<std::int64_t>(i, 0), shape[d] - 1);
            }
            index[d] = i;
        }
        out[static_cast<std::size_t>(flat)] = x[at(index, shape)];
    }
    return out;
}

inline Floats triangle(const Floats& x, const Dims& shape, std::int64_t diagonal, bool upper) {
    Floats out(x.size());
    for (std::int64_t flat = 0; flat < count(shape); ++flat) {
        const Dims index = unravel(flat, shape);
        const std::int64_t i = index[index.size() - 2];
        const std::int64_t j = index[index.size() - 1];
        const bool keep = upper ? j - i >= diagonal : j - i <= diagonal;
        out[static_cast<std::size_t>(flat)] = keep ? x[static_cast<std::size_t>(flat)] : 0.0f;
    }
    return out;
}

// ---- reductions --------------------------------------------------------------------------------

// shape and target of one rank; target sizes equal shape or are 1.
inline std::vector<double> sum_to_shape(const Floats& x, const Dims& shape, const Dims& target) {
    std::vector<double> out(static_cast<std::size_t>(count(target)), 0.0);
    for (std::int64_t flat = 0; flat < count(shape); ++flat) {
        Dims index = unravel(flat, shape);
        for (std::size_t d = 0; d < index.size(); ++d) {
            if (target[d] == 1) {
                index[d] = 0;
            }
        }
        out[at(index, target)] += x[static_cast<std::size_t>(flat)];
    }
    return out;
}

// ---- gathers and scatters ----------------------------------------------------------------------

// Zeros of input_shape, plus every gradient element added at the position gather read it from.
inline Floats gather_backward(const Floats& gradient, const std::vector<std::int64_t>& index,
                              const Dims& index_shape, const Dims& input_shape, int axis) {
    Floats out(static_cast<std::size_t>(count(input_shape)), 0.0f);
    for (std::int64_t flat = 0; flat < count(index_shape); ++flat) {
        Dims target = unravel(flat, index_shape);
        target[static_cast<std::size_t>(axis)] = index[static_cast<std::size_t>(flat)];
        out[at(target, input_shape)] += gradient[static_cast<std::size_t>(flat)];
    }
    return out;
}

inline Floats index_select_backward(const Floats& gradient, const std::vector<std::int64_t>& index,
                                    const Dims& input_shape, int axis) {
    Dims gradient_shape = input_shape;
    gradient_shape[static_cast<std::size_t>(axis)] = static_cast<std::int64_t>(index.size());
    Floats out(static_cast<std::size_t>(count(input_shape)), 0.0f);
    for (std::int64_t flat = 0; flat < count(gradient_shape); ++flat) {
        Dims target = unravel(flat, gradient_shape);
        auto& a = target[static_cast<std::size_t>(axis)];
        a = index[static_cast<std::size_t>(a)];
        out[at(target, input_shape)] += gradient[static_cast<std::size_t>(flat)];
    }
    return out;
}

// 0 assign, 1 sum, 2 prod, 3 mean, 4 amax, 5 amin (the order of cpu::ScatterReduce).
inline Floats scatter(const Floats& x, const Dims& shape, int axis,
                      const std::vector<std::int64_t>& index, const Dims& index_shape,
                      const Floats& src, const Dims& src_shape, int reduce, bool include_self) {
    Floats out = x;
    std::vector<int> contributions(x.size(), 0);
    for (std::int64_t flat = 0; flat < count(index_shape); ++flat) {
        const Dims position = unravel(flat, index_shape);
        Dims target = position;
        target[static_cast<std::size_t>(axis)] = index[static_cast<std::size_t>(flat)];
        const std::size_t t = at(target, shape);
        const float v = src[at(position, src_shape)];
        if (reduce == 0) {
            out[t] = v;
            continue;
        }
        if (contributions[t]++ == 0 && !include_self) {
            out[t] = reduce == 2   ? 1.0f
                     : reduce == 4 ? -std::numeric_limits<float>::infinity()
                     : reduce == 5 ? std::numeric_limits<float>::infinity()
                                   : 0.0f;
        }
        float& o = out[t];
        if (reduce == 1 || reduce == 3) {
            o += v;
        } else if (reduce == 2) {
            o *= v;
        } else if (std::isnan(o) || std::isnan(v)) {
            o = std::numeric_limits<float>::quiet_NaN();
        } else {
            o = reduce == 4 ? std::max(o, v) : std::min(o, v);
        }
    }
    if (reduce == 3) {
        for (std::size_t t = 0; t < out.size(); ++t) {
            if (contributions[t] > 0) {
                out[t] /= static_cast<float>(contributions[t] + (include_self ? 1 : 0));
            }
        }
    }
    return out;
}

// x[rows[b], :] = values[b, :] (the last write wins) or += (accumulate), for b in order.
inline Floats index_put_rows(const Floats& x, std::int64_t inner,
                             const std::vector<std::int64_t>& rows, const Floats& values,
                             bool accumulate) {
    Floats out = x;
    for (std::size_t b = 0; b < rows.size(); ++b) {
        for (std::int64_t k = 0; k < inner; ++k) {
            float& o = out[static_cast<std::size_t>(rows[b] * inner + k)];
            const float v =
                values[b * static_cast<std::size_t>(inner) + static_cast<std::size_t>(k)];
            o = accumulate ? o + v : v;
        }
    }
    return out;
}

// ---- masks -------------------------------------------------------------------------------------

inline Floats masked_select(const Floats& x, const std::vector<std::uint8_t>& mask) {
    Floats out;
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (mask[i] != 0) {
            out.push_back(x[i]);
        }
    }
    return out;
}

inline Floats masked_scatter(const Floats& x, const std::vector<std::uint8_t>& mask,
                             const Floats& source) {
    Floats out = x;
    std::size_t next = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (mask[i] != 0) {
            out[i] = source[next++];
        }
    }
    return out;
}

inline std::vector<std::int64_t> nonzero(const Floats& x, const Dims& shape) {
    std::vector<std::int64_t> out;
    for (std::int64_t flat = 0; flat < count(shape); ++flat) {
        const float v = x[static_cast<std::size_t>(flat)];
        if (v != 0.0f || std::isnan(v)) {
            const Dims index = unravel(flat, shape);
            out.insert(out.end(), index.begin(), index.end());
        }
    }
    return out;
}

// One-hot of the first maximum along `axis`; a NaN beats every number and the first NaN wins.
inline Floats hardmax(const Floats& x, const Dims& shape, int axis) {
    Floats out(x.size(), 0.0f);
    const auto a = static_cast<std::size_t>(axis);
    for (std::int64_t flat = 0; flat < count(shape); ++flat) {
        Dims index = unravel(flat, shape);
        if (index[a] != 0) {
            continue; // visit each line once, from its first element
        }
        std::int64_t best = 0;
        for (std::int64_t r = 1; r < shape[a]; ++r) {
            Dims candidate = index;
            candidate[a] = r;
            Dims current = index;
            current[a] = best;
            const float v = x[at(candidate, shape)];
            const float b = x[at(current, shape)];
            if (!std::isnan(b) && (std::isnan(v) || v > b)) {
                best = r;
            }
        }
        index[a] = best;
        out[at(index, shape)] = 1.0f;
    }
    return out;
}

// ---- group normalization -------------------------------------------------------------------------

// y and, for an upstream gradient dy, dx / dw / db of group_norm over x = [n, c, s], in double,
// straight from the definitions: mean and biased variance per (sample, group), and the gradient
// as the Jacobian-vector product written out term by term.
struct GroupNormResult {
    std::vector<double> y, dx, dw, db;
};

inline GroupNormResult group_norm(const Floats& x, const Floats& dy, const Floats& w,
                                  const Floats& b, std::int64_t n, std::int64_t c, std::int64_t s,
                                  std::int64_t groups, double eps) {
    GroupNormResult r;
    r.y.assign(x.size(), 0.0);
    r.dx.assign(x.size(), 0.0);
    r.dw.assign(static_cast<std::size_t>(c), 0.0);
    r.db.assign(static_cast<std::size_t>(c), 0.0);
    const std::int64_t per = c / groups;
    const std::int64_t len = per * s;
    for (std::int64_t line = 0; line < n * groups; ++line) {
        const std::size_t base = static_cast<std::size_t>(line * len);
        double mean = 0.0;
        for (std::int64_t i = 0; i < len; ++i) {
            mean += x[base + static_cast<std::size_t>(i)];
        }
        mean /= static_cast<double>(len);
        double var = 0.0;
        for (std::int64_t i = 0; i < len; ++i) {
            const double d = x[base + static_cast<std::size_t>(i)] - mean;
            var += d * d;
        }
        var /= static_cast<double>(len);
        const double inv = 1.0 / std::sqrt(var + eps);
        // xhat_i = (x_i - mean) * inv; dL/dxhat_i = dy_i * w_c.
        // dL/dx_j = inv * (g_j - mean(g) - xhat_j * mean(g * xhat)).
        double mean_g = 0.0, mean_gx = 0.0;
        for (std::int64_t i = 0; i < len; ++i) {
            const std::size_t p = base + static_cast<std::size_t>(i);
            const std::int64_t ch = line % groups * per + i / s;
            const double xhat = (x[p] - mean) * inv;
            const double wc = w.empty() ? 1.0 : w[static_cast<std::size_t>(ch)];
            const double bc = b.empty() ? 0.0 : b[static_cast<std::size_t>(ch)];
            r.y[p] = xhat * wc + bc;
            if (!dy.empty()) {
                const double g = dy[p] * wc;
                mean_g += g;
                mean_gx += g * xhat;
                r.dw[static_cast<std::size_t>(ch)] += dy[p] * xhat;
                r.db[static_cast<std::size_t>(ch)] += dy[p];
            }
        }
        if (dy.empty()) {
            continue;
        }
        mean_g /= static_cast<double>(len);
        mean_gx /= static_cast<double>(len);
        for (std::int64_t i = 0; i < len; ++i) {
            const std::size_t p = base + static_cast<std::size_t>(i);
            const std::int64_t ch = line % groups * per + i / s;
            const double xhat = (x[p] - mean) * inv;
            const double wc = w.empty() ? 1.0 : w[static_cast<std::size_t>(ch)];
            r.dx[p] = inv * (dy[p] * wc - mean_g - xhat * mean_gx);
        }
    }
    return r;
}

} // namespace reference
