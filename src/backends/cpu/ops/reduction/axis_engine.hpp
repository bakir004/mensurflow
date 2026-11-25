// The loops shared by the axis reductions in axis_reductions.cpp (private to the CPU backend).
//
// A reduction is an object `op` with
//   using Acc = ...;                         the running state of one output
//   Acc identity() const;                    the state of an empty reduction
//   void add(Acc& a, std::int64_t k) const;  adds element k (a flat index into x) to a
//   void merge(Acc& a, const Acc& b) const;  a = a followed by b
// and optionally
//   void block(std::int64_t start, std::int64_t inner, std::int64_t count, std::int64_t n,
//              Acc* acc) const;
// which reduces rows [0, count) of positions start .. start + n (row stride inner) itself, for a
// reduction that is faster in two passes (logsumexp: the maximum, then the exponentials). A
// `store(position, acc)` callback writes output position o * inner + i.
//
// Order of the work, which fixes the bits of the result:
// * a contiguous line (inner == 1) runs as 8 interleaved lanes (element r goes to lane r % 8),
//   merged in lane order at the end, so the update vectorizes and the dependency chain is short;
// * a strided axis (inner > 1) updates up to strided_chunk neighbouring positions per pass over
//   the axis, reading contiguous memory.
// The work is a list of items (o, chunk of positions). The sequential and the parallel versions use
// the same per-item loops; the parallel version only differs when it splits the axis into blocks
// (see splits_axis in axis_reductions.hpp).
#pragma once

#include "backends/cpu/ops/reduction/axis_reductions.hpp"
#include "backends/cpu/parallel.hpp"

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace mensurflow::cpu::axis {

constexpr std::int64_t lanes = 8;
constexpr std::int64_t strided_chunk = 256;
// Elements a parallel piece should hold at least, so short calls stay on one thread.
constexpr std::int64_t min_piece_elements = std::int64_t{1} << 15;

inline std::int64_t chunk_count(const AxisDims& d) {
    return (d.inner + strided_chunk - 1) / strided_chunk;
}
inline std::int64_t chunk_length(const AxisDims& d) { return std::min(d.inner, strided_chunk); }
// Rows per block when the axis is split: about reduction_block elements of one chunk.
inline std::int64_t block_rows(const AxisDims& d) {
    return std::max<std::int64_t>(1, reduction_block / std::max<std::int64_t>(chunk_length(d), 1));
}

template <class Op, class = void> struct has_block : std::false_type {};
template <class Op>
struct has_block<Op, std::void_t<decltype(std::declval<const Op&>().block(
                         std::int64_t{}, std::int64_t{}, std::int64_t{}, std::int64_t{},
                         static_cast<typename Op::Acc*>(nullptr)))>> : std::true_type {};

// The reduction of elements start, start + 1, ..., start + n - 1.
template <class Op> typename Op::Acc reduce_contiguous(const Op& op, std::int64_t start,
                                                       std::int64_t n) {
    using Acc = typename Op::Acc;
    Acc lane[lanes];
    for (Acc& a : lane) {
        a = op.identity();
    }
    std::int64_t r = 0;
    for (; r + lanes <= n; r += lanes) {
        for (std::int64_t l = 0; l < lanes; ++l) {
            op.add(lane[l], start + r + l);
        }
    }
    for (std::int64_t l = 0; r < n; ++r, ++l) {
        op.add(lane[l], start + r);
    }
    for (std::int64_t l = 1; l < lanes; ++l) {
        op.merge(lane[0], lane[l]);
    }
    return lane[0];
}

// acc[j] = the reduction of elements start + j + r * inner for r in [0, count), j in [0, n).
template <class Op>
void reduce_strided(const Op& op, std::int64_t start, std::int64_t inner, std::int64_t count,
                    std::int64_t n, typename Op::Acc* acc) {
    for (std::int64_t j = 0; j < n; ++j) {
        acc[j] = op.identity();
    }
    for (std::int64_t r = 0; r < count; ++r) {
        const std::int64_t row = start + r * inner;
        for (std::int64_t j = 0; j < n; ++j) {
            op.add(acc[j], row + j);
        }
    }
}

// Output positions [o, i0 .. i0 + n) of an axis reduction, each over rows [r0, r1).
template <class Op>
void reduce_positions(const Op& op, const AxisDims& d, std::int64_t o, std::int64_t i0,
                      std::int64_t n, std::int64_t r0, std::int64_t r1, typename Op::Acc* acc) {
    const std::int64_t start = (o * d.width + r0) * d.inner + i0;
    if constexpr (has_block<Op>::value) {
        op.block(start, d.inner, r1 - r0, n, acc);
    } else if (d.inner == 1) {
        acc[0] = reduce_contiguous(op, start, r1 - r0);
    } else {
        reduce_strided(op, start, d.inner, r1 - r0, n, acc);
    }
}

// Items [b, e) of the unsplit work, each (o, chunk) over the whole axis.
template <class Op, class Store>
void reduce_items(const Op& op, const AxisDims& d, std::int64_t b, std::int64_t e, Store& store) {
    using Acc = typename Op::Acc;
    const std::int64_t chunks = chunk_count(d);
    std::vector<Acc> acc(static_cast<std::size_t>(chunk_length(d)));
    for (std::int64_t item = b; item < e; ++item) {
        const std::int64_t o = item / chunks;
        const std::int64_t i0 = (item % chunks) * strided_chunk;
        const std::int64_t n = std::min(strided_chunk, d.inner - i0);
        reduce_positions(op, d, o, i0, n, 0, d.width, acc.data());
        for (std::int64_t j = 0; j < n; ++j) {
            store(o * d.inner + i0 + j, acc[static_cast<std::size_t>(j)]);
        }
    }
}

template <class Op, class Store> void reduce_sequential(const Op& op, const AxisDims& d,
                                                        Store&& store) {
    reduce_items(op, d, 0, d.outer * chunk_count(d), store);
}

template <class Op, class Store> void reduce_parallel(const Op& op, const AxisDims& d,
                                                      Store&& store) {
    using Acc = typename Op::Acc;
    if (d.outer * d.inner == 0) {
        return;
    }
    const std::int64_t chunks = chunk_count(d);
    const std::int64_t items = d.outer * chunks;
    if (!splits_axis(d)) {
        const std::int64_t grain = grain_for(
            min_piece_elements, std::max<std::int64_t>(d.width, 1) * chunk_length(d));
        parallel_for(items, grain,
                     [&](std::int64_t b, std::int64_t e) { reduce_items(op, d, b, e, store); });
        return;
    }
    // Few items and a long axis: every item cut into fixed blocks of rows, each reduced on its own,
    // merged in block order.
    const std::int64_t rows = block_rows(d);
    const std::int64_t blocks = (d.width + rows - 1) / rows;
    const std::int64_t len = chunk_length(d);
    std::vector<Acc> partial(static_cast<std::size_t>(items * blocks * len));
    parallel_for(items * blocks, 1, [&](std::int64_t b, std::int64_t e) {
        for (std::int64_t unit = b; unit < e; ++unit) {
            const std::int64_t item = unit / blocks;
            const std::int64_t o = item / chunks;
            const std::int64_t i0 = (item % chunks) * strided_chunk;
            const std::int64_t n = std::min(strided_chunk, d.inner - i0);
            const std::int64_t r0 = (unit % blocks) * rows;
            reduce_positions(op, d, o, i0, n, r0, std::min(d.width, r0 + rows),
                             partial.data() + static_cast<std::size_t>(unit * len));
        }
    });
    for (std::int64_t item = 0; item < items; ++item) {
        const std::int64_t o = item / chunks;
        const std::int64_t i0 = (item % chunks) * strided_chunk;
        const std::int64_t n = std::min(strided_chunk, d.inner - i0);
        for (std::int64_t j = 0; j < n; ++j) {
            Acc acc = partial[static_cast<std::size_t>((item * blocks) * len + j)];
            for (std::int64_t blk = 1; blk < blocks; ++blk) {
                op.merge(acc, partial[static_cast<std::size_t>((item * blocks + blk) * len + j)]);
            }
            store(o * d.inner + i0 + j, acc);
        }
    }
}

template <class Op, class Store>
void reduce(bool parallel, const Op& op, const AxisDims& d, Store&& store) {
    if (parallel) {
        reduce_parallel(op, d, store);
    } else {
        reduce_sequential(op, d, store);
    }
}

// body(o, r0, r1) over every element of x, a call covering rows [r0, r1) of line o and all inner
// positions: on one thread, or split into pieces of about map_rows_elements elements.
constexpr std::int64_t map_rows_elements = 4096;

template <class Body> void map_elements(bool parallel, const AxisDims& d, Body&& body) {
    if (d.outer * d.width * d.inner == 0) {
        return;
    }
    const std::int64_t rows = std::max<std::int64_t>(1, map_rows_elements / d.inner);
    const std::int64_t per_line = (d.width + rows - 1) / rows;
    auto run = [&](std::int64_t b, std::int64_t e) {
        for (std::int64_t unit = b; unit < e; ++unit) {
            const std::int64_t o = unit / per_line;
            const std::int64_t r0 = (unit % per_line) * rows;
            body(o, r0, std::min(d.width, r0 + rows));
        }
    };
    const std::int64_t units = d.outer * per_line;
    if (!parallel) {
        run(0, units);
        return;
    }
    parallel_for(units, grain_for(min_piece_elements, rows * d.inner), run);
}

} // namespace mensurflow::cpu::axis
