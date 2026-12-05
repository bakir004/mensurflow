// Naive references for the shape and indexing ops of the 2026-12-01 plan: element by element
// through full multi-indices, slow and obviously correct, sharing nothing with the kernels.
// depth_to_space / space_to_depth and space_to_batch / batch_to_space are written as the
// reshape-and-permute definitions of ONNX and TensorFlow (a generic permute below), not with the
// kernels' index formulas. Copies are compared bit for bit; the sums (scatter_nd with accumulation,
// the as_strided gradient) add in float in row-major order, the kernels' documented order, so they
// too are compared bit for bit.
#pragma once

#include "reference/movement.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace reference {

using Floats = std::vector<float>;
using Indices = std::vector<std::int64_t>;

// out = x of `shape` with its dimensions reordered: out dimension i is input dimension perm[i].
inline Floats permute(const Floats& x, const Dims& shape, const std::vector<int>& perm) {
    Dims out_shape(perm.size());
    for (std::size_t i = 0; i < perm.size(); ++i) {
        out_shape[i] = shape[static_cast<std::size_t>(perm[i])];
    }
    Floats out(x.size());
    for (std::int64_t flat = 0; flat < count(out_shape); ++flat) {
        const Dims o = unravel(flat, out_shape);
        Dims in(shape.size());
        for (std::size_t i = 0; i < perm.size(); ++i) {
            in[static_cast<std::size_t>(perm[i])] = o[i];
        }
        out[static_cast<std::size_t>(flat)] = x[static_cast<std::size_t>(ravel(in, shape))];
    }
    return out;
}

// ---- gather_nd / scatter_nd ----------------------------------------------------------------------

// The element offset in x of the slice that tuple j of `indices` addresses, and the slice length.
inline std::int64_t tuple_offset(const Dims& x_shape, const Indices& indices,
                                 const Dims& index_shape, int batch_dims, std::int64_t j) {
    const std::int64_t k = index_shape.back();
    Dims lead(index_shape.begin(), index_shape.end() - 1);
    const Dims position = unravel(j, lead);
    Dims start(x_shape.size(), 0);
    for (int d = 0; d < batch_dims; ++d) {
        start[static_cast<std::size_t>(d)] = position[static_cast<std::size_t>(d)];
    }
    for (std::int64_t e = 0; e < k; ++e) {
        start[static_cast<std::size_t>(batch_dims + e)] =
            indices[static_cast<std::size_t>(j * k + e)];
    }
    return ravel(start, x_shape);
}

// The number of tuples: the product of every dimension of the index shape but the last.
inline std::int64_t tuple_count(const Dims& index_shape) {
    std::int64_t n = 1;
    for (std::size_t d = 0; d + 1 < index_shape.size(); ++d) {
        n *= index_shape[d];
    }
    return n;
}

inline std::int64_t slice_length(const Dims& x_shape, int first) {
    return count(Dims(x_shape.begin() + first, x_shape.end()));
}

inline Floats gather_nd(const Floats& x, const Dims& x_shape, const Indices& indices,
                        const Dims& index_shape, int batch_dims) {
    const int first = batch_dims + static_cast<int>(index_shape.back());
    const std::int64_t length = slice_length(x_shape, first);
    const std::int64_t tuples = tuple_count(index_shape);
    Floats out;
    for (std::int64_t j = 0; j < tuples; ++j) {
        const std::int64_t at = tuple_offset(x_shape, indices, index_shape, batch_dims, j);
        for (std::int64_t i = 0; i < length; ++i) {
            out.push_back(x[static_cast<std::size_t>(at + i)]);
        }
    }
    return out;
}

// Tuples in row-major order: the last write wins, or the updates add up in that order.
inline Floats scatter_nd(const Floats& x, const Dims& x_shape, const Indices& indices,
                         const Dims& index_shape, const Floats& updates, bool accumulate) {
    Floats out = x;
    const std::int64_t length = slice_length(x_shape, static_cast<int>(index_shape.back()));
    const std::int64_t tuples = tuple_count(index_shape);
    for (std::int64_t j = 0; j < tuples; ++j) {
        const std::int64_t at = tuple_offset(x_shape, indices, index_shape, 0, j);
        for (std::int64_t i = 0; i < length; ++i) {
            float& target = out[static_cast<std::size_t>(at + i)];
            const float value = updates[static_cast<std::size_t>(j * length + i)];
            target = accumulate ? target + value : value;
        }
    }
    return out;
}

// ---- as_strided -----------------------------------------------------------------------------------

inline std::int64_t strided_position(const Dims& index, const Dims& strides, std::int64_t offset) {
    std::int64_t position = offset;
    for (std::size_t d = 0; d < index.size(); ++d) {
        position += index[d] * strides[d];
    }
    return position;
}

inline Floats as_strided(const Floats& storage, const Dims& shape, const Dims& strides,
                         std::int64_t offset) {
    Floats out(static_cast<std::size_t>(count(shape)));
    for (std::int64_t flat = 0; flat < count(shape); ++flat) {
        out[static_cast<std::size_t>(flat)] = storage[static_cast<std::size_t>(
            strided_position(unravel(flat, shape), strides, offset))];
    }
    return out;
}

// zeros(n), then the gradient added at every position the view reads, in row-major order.
inline Floats as_strided_gradient(std::int64_t n, const Floats& gradient, const Dims& shape,
                                  const Dims& strides, std::int64_t offset) {
    Floats out(static_cast<std::size_t>(n), 0.0f);
    for (std::int64_t flat = 0; flat < count(shape); ++flat) {
        out[static_cast<std::size_t>(strided_position(unravel(flat, shape), strides, offset))] +=
            gradient[static_cast<std::size_t>(flat)];
    }
    return out;
}

// ---- depth_to_space / space_to_depth (ONNX's definitions) ------------------------------------------

// ONNX DepthToSpace: DCR reshapes [N, C, H, W] to [N, b, b, C/b^2, H, W] and permutes
// (0, 3, 4, 1, 5, 2); CRD reshapes to [N, C/b^2, b, b, H, W] and permutes (0, 1, 4, 2, 5, 3).
inline Floats depth_to_space(const Floats& x, const Dims& shape, std::int64_t b, bool crd) {
    const std::int64_t n = shape[0], c = shape[1] / (b * b), h = shape[2], w = shape[3];
    return crd ? permute(x, {n, c, b, b, h, w}, {0, 1, 4, 2, 5, 3})
               : permute(x, {n, b, b, c, h, w}, {0, 3, 4, 1, 5, 2});
}

// ONNX SpaceToDepth (DCR): reshape [N, C, H, W] to [N, C, H/b, b, W/b, b], permute
// (0, 3, 5, 1, 2, 4); CRD (pixel_unshuffle) permutes (0, 1, 3, 5, 2, 4).
inline Floats space_to_depth(const Floats& x, const Dims& shape, std::int64_t b, bool crd) {
    const Dims split{shape[0], shape[1], shape[2] / b, b, shape[3] / b, b};
    return crd ? permute(x, split, {0, 1, 3, 5, 2, 4}) : permute(x, split, {0, 3, 5, 1, 2, 4});
}

// ---- space_to_batch / batch_to_space (TensorFlow's definitions) ------------------------------------

// x is [batch, middle, space..., inner] (m blocked dimensions). TensorFlow: pad, reshape to
// [batch, middle, T_1, b_1, ..., T_m, b_m, inner], permute the b's to the front
// [b_1, ..., b_m, batch, middle, T_1, ..., T_m, inner], reshape.
inline Floats space_to_batch(const Floats& x, const Dims& shape, const Dims& block,
                             const Dims& paddings) {
    const std::size_t m = block.size();
    Dims padded = shape;
    for (std::size_t d = 0; d < m; ++d) {
        padded[2 + d] += paddings[2 * d] + paddings[2 * d + 1];
    }
    Floats p(static_cast<std::size_t>(count(padded)), 0.0f);
    for (std::int64_t flat = 0; flat < count(shape); ++flat) {
        Dims index = unravel(flat, shape);
        for (std::size_t d = 0; d < m; ++d) {
            index[2 + d] += paddings[2 * d];
        }
        p[static_cast<std::size_t>(ravel(index, padded))] = x[static_cast<std::size_t>(flat)];
    }
    Dims split{shape[0], shape[1]};
    std::vector<int> perm;
    for (std::size_t d = 0; d < m; ++d) {
        split.push_back(padded[2 + d] / block[d]);
        split.push_back(block[d]);
        perm.push_back(static_cast<int>(3 + 2 * d)); // the b's first
    }
    split.push_back(shape.back());
    perm.push_back(0);
    perm.push_back(1);
    for (std::size_t d = 0; d < m; ++d) {
        perm.push_back(static_cast<int>(2 + 2 * d));
    }
    perm.push_back(static_cast<int>(2 + 2 * m));
    return permute(p, split, perm);
}

// x is [prod(block) * batch, middle, T..., inner]. TensorFlow: reshape to
// [b_1, ..., b_m, batch, middle, T_1, ..., T_m, inner], permute to
// [batch, middle, T_1, b_1, ..., T_m, b_m, inner], reshape, crop.
inline Floats batch_to_space(const Floats& x, const Dims& shape, const Dims& block,
                             const Dims& crops) {
    const std::size_t m = block.size();
    const std::int64_t blocks = count(block);
    Dims split(block.begin(), block.end());
    split.push_back(shape[0] / blocks);
    split.push_back(shape[1]);
    for (std::size_t d = 0; d < m; ++d) {
        split.push_back(shape[2 + d]);
    }
    split.push_back(shape.back());
    std::vector<int> perm{static_cast<int>(m), static_cast<int>(m + 1)};
    for (std::size_t d = 0; d < m; ++d) {
        perm.push_back(static_cast<int>(m + 2 + d));
        perm.push_back(static_cast<int>(d));
    }
    perm.push_back(static_cast<int>(2 * m + 2));
    const Floats full = permute(x, split, perm);
    Dims full_shape{shape[0] / blocks, shape[1]};
    Dims out_shape = full_shape;
    for (std::size_t d = 0; d < m; ++d) {
        full_shape.push_back(shape[2 + d] * block[d]);
        out_shape.push_back(shape[2 + d] * block[d] - crops[2 * d] - crops[2 * d + 1]);
    }
    full_shape.push_back(shape.back());
    out_shape.push_back(shape.back());
    Floats out(static_cast<std::size_t>(count(out_shape)));
    for (std::int64_t flat = 0; flat < count(out_shape); ++flat) {
        Dims index = unravel(flat, out_shape);
        for (std::size_t d = 0; d < m; ++d) {
            index[2 + d] += crops[2 * d];
        }
        out[static_cast<std::size_t>(flat)] =
            full[static_cast<std::size_t>(ravel(index, full_shape))];
    }
    return out;
}

// ---- reverse_sequence -------------------------------------------------------------------------------

inline Floats reverse_sequence(const Floats& x, const Dims& shape, const Indices& lengths,
                               int seq_axis, int batch_axis) {
    Floats out(x.size());
    for (std::int64_t flat = 0; flat < count(shape); ++flat) {
        Dims index = unravel(flat, shape);
        const std::int64_t length =
            lengths[static_cast<std::size_t>(index[static_cast<std::size_t>(batch_axis)])];
        std::int64_t& t = index[static_cast<std::size_t>(seq_axis)];
        if (t < length) {
            t = length - 1 - t;
        }
        out[static_cast<std::size_t>(flat)] = x[static_cast<std::size_t>(ravel(index, shape))];
    }
    return out;
}

// ---- unique -----------------------------------------------------------------------------------------

struct Unique {
    Floats values;
    Indices inverse, counts;
};

// The numbers in ascending order (-0 == +0, the first in input order kept), then every NaN in input
// order as a value of its own. inverse by looking each element up.
inline Unique unique(const Floats& x) {
    std::vector<std::size_t> numbers;
    std::vector<std::size_t> nans;
    for (std::size_t i = 0; i < x.size(); ++i) {
        (std::isnan(x[i]) ? nans : numbers).push_back(i);
    }
    std::stable_sort(numbers.begin(), numbers.end(),
                     [&](std::size_t a, std::size_t b) { return x[a] < x[b]; });
    Unique u;
    u.inverse.assign(x.size(), -1);
    for (const std::size_t i : numbers) {
        if (u.values.empty() || !(u.values.back() == x[i])) {
            u.values.push_back(x[i]);
            u.counts.push_back(0);
        }
        u.inverse[i] = static_cast<std::int64_t>(u.values.size()) - 1;
        ++u.counts.back();
    }
    for (const std::size_t i : nans) {
        u.values.push_back(x[i]);
        u.counts.push_back(1);
        u.inverse[i] = static_cast<std::int64_t>(u.values.size()) - 1;
    }
    return u;
}

} // namespace reference
