#include "backends/cpu/ops/reduction/segment.hpp"

#include "backends/cpu/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace mensurflow::cpu {

namespace {

constexpr std::int64_t column_chunk = 256;
constexpr std::int64_t min_piece_elements = std::int64_t{1} << 14;

double initial(SegmentOp op) {
    switch (op) {
    case SegmentOp::Sum:
        return 0.0;
    case SegmentOp::Prod:
        return 1.0;
    case SegmentOp::Max:
        return std::numeric_limits<float>::lowest();
    case SegmentOp::Min:
        return std::numeric_limits<float>::max();
    }
    return 0.0;
}

inline void accumulate(double& acc, float v, SegmentOp op) {
    switch (op) {
    case SegmentOp::Sum:
        acc += v;
        break;
    case SegmentOp::Prod:
        acc *= v;
        break;
    case SegmentOp::Max:
        if (!std::isnan(acc) && (std::isnan(v) || v > acc)) {
            acc = v;
        }
        break;
    case SegmentOp::Min:
        if (!std::isnan(acc) && (std::isnan(v) || v < acc)) {
            acc = v;
        }
        break;
    }
}

// Combines two partial results of the same segment, the first covering earlier rows.
inline void merge(double& acc, double next, SegmentOp op) {
    switch (op) {
    case SegmentOp::Sum:
        acc += next;
        break;
    case SegmentOp::Prod:
        acc *= next;
        break;
    case SegmentOp::Max:
    case SegmentOp::Min:
        // A partial result is the lowest/largest float for an empty block, which loses to (or ties
        // with) any value, and keeps a NaN it met.
        accumulate(acc, static_cast<float>(next), op);
        break;
    }
}

// Rows per block of the row-block path, about 2^15 elements.
std::int64_t segment_block_rows(const SegmentShape& s) {
    return std::max<std::int64_t>(1, (std::int64_t{1} << 15) / std::max<std::int64_t>(s.inner, 1));
}

// The row-block path: fewer than 64 (segment, column chunk) items, at most 4096 outputs, and at
// least four blocks of rows. A function of the shape only.
bool splits_rows(const SegmentShape& s) {
    const std::int64_t items = s.segments * ((s.inner + column_chunk - 1) / column_chunk);
    return items < 64 && s.segments * s.inner <= 4096 && s.rows >= 4 * segment_block_rows(s);
}

// Rows grouped by segment: rows of segment k are order[start[k] .. start[k + 1]), increasing.
struct Groups {
    std::vector<std::int64_t> start, order;
};

Groups group_rows(const std::int64_t* ids, const SegmentShape& s) {
    Groups g;
    g.start.assign(static_cast<std::size_t>(s.segments + 1), 0);
    for (std::int64_t r = 0; r < s.rows; ++r) {
        ++g.start[static_cast<std::size_t>(ids[r] + 1)];
    }
    for (std::size_t k = 1; k < g.start.size(); ++k) {
        g.start[k] += g.start[k - 1];
    }
    g.order.resize(static_cast<std::size_t>(s.rows));
    std::vector<std::int64_t> next(g.start.begin(), g.start.end() - 1);
    for (std::int64_t r = 0; r < s.rows; ++r) {
        g.order[static_cast<std::size_t>(next[static_cast<std::size_t>(ids[r])]++)] = r;
    }
    return g;
}

// Items are (segment, chunk of up to column_chunk columns).
struct Item {
    std::int64_t segment, c0, c1;
};

Item item_at(const SegmentShape& s, std::int64_t item) {
    const std::int64_t chunks = (s.inner + column_chunk - 1) / column_chunk;
    const std::int64_t c0 = (item % chunks) * column_chunk;
    return {item / chunks, c0, std::min(s.inner, c0 + column_chunk)};
}

std::int64_t item_count(const SegmentShape& s) {
    return s.segments * ((s.inner + column_chunk - 1) / column_chunk);
}

void reduce_items(const float* data, float* out, const SegmentShape& s, SegmentOp op,
                  const Groups& g, std::int64_t begin, std::int64_t end) {
    std::vector<double> acc(static_cast<std::size_t>(std::min(s.inner, column_chunk)));
    for (std::int64_t index = begin; index < end; ++index) {
        const Item it = item_at(s, index);
        std::fill(acc.begin(), acc.end(), initial(op));
        const auto k = static_cast<std::size_t>(it.segment);
        for (std::int64_t q = g.start[k]; q < g.start[k + 1]; ++q) {
            const float* row = data + g.order[static_cast<std::size_t>(q)] * s.inner;
            for (std::int64_t c = it.c0; c < it.c1; ++c) {
                accumulate(acc[static_cast<std::size_t>(c - it.c0)], row[c], op);
            }
        }
        float* dst = out + it.segment * s.inner;
        for (std::int64_t c = it.c0; c < it.c1; ++c) {
            dst[c] = static_cast<float>(acc[static_cast<std::size_t>(c - it.c0)]);
        }
    }
}

bool same_value(float a, float b) { return a == b || (std::isnan(a) && std::isnan(b)); }

void backward_items(const float* data, const float* out, const float* grad, float* grad_data,
                    const SegmentShape& s, SegmentOp op, const Groups& g, std::int64_t begin,
                    std::int64_t end) {
    std::vector<double> prefix;
    for (std::int64_t index = begin; index < end; ++index) {
        const Item it = item_at(s, index);
        const auto k = static_cast<std::size_t>(it.segment);
        const std::int64_t first = g.start[k];
        const std::int64_t last = g.start[k + 1];
        const float* gk = grad + it.segment * s.inner;
        const float* ok = out + it.segment * s.inner;
        auto row_of = [&](std::int64_t q) { return g.order[static_cast<std::size_t>(q)]; };
        for (std::int64_t c = it.c0; c < it.c1; ++c) {
            if (op == SegmentOp::Sum) {
                for (std::int64_t q = first; q < last; ++q) {
                    grad_data[row_of(q) * s.inner + c] = gk[c];
                }
            } else if (op == SegmentOp::Max || op == SegmentOp::Min) {
                std::int64_t ties = 0;
                for (std::int64_t q = first; q < last; ++q) {
                    ties += same_value(data[row_of(q) * s.inner + c], ok[c]) ? 1 : 0;
                }
                const float share = ties > 0 ? gk[c] / static_cast<float>(ties) : 0.0f;
                for (std::int64_t q = first; q < last; ++q) {
                    const std::int64_t at = row_of(q) * s.inner + c;
                    grad_data[at] = same_value(data[at], ok[c]) ? share : 0.0f;
                }
            } else {
                // Product of the others: prefix products forward, then suffix products backward.
                prefix.resize(static_cast<std::size_t>(last - first));
                double running = 1.0;
                for (std::int64_t q = first; q < last; ++q) {
                    prefix[static_cast<std::size_t>(q - first)] = running;
                    running *= data[row_of(q) * s.inner + c];
                }
                double suffix = 1.0;
                for (std::int64_t q = last; q-- > first;) {
                    const std::int64_t at = row_of(q) * s.inner + c;
                    grad_data[at] = static_cast<float>(static_cast<double>(gk[c]) *
                                                       prefix[static_cast<std::size_t>(q - first)] *
                                                       suffix);
                    suffix *= data[at];
                }
            }
        }
    }
}

} // namespace

void segment_reduce_f32_sequential(const float* data, const std::int64_t* ids, float* out,
                                   const SegmentShape& s, SegmentOp op) {
    // The plain loop over rows in order, with a double accumulator per output.
    std::vector<double> acc(static_cast<std::size_t>(s.segments * s.inner), initial(op));
    for (std::int64_t r = 0; r < s.rows; ++r) {
        const float* row = data + r * s.inner;
        double* dst = acc.data() + ids[r] * s.inner;
        for (std::int64_t c = 0; c < s.inner; ++c) {
            accumulate(dst[c], row[c], op);
        }
    }
    for (std::size_t k = 0; k < acc.size(); ++k) {
        out[k] = static_cast<float>(acc[k]);
    }
}

void segment_reduce_f32_parallel(const float* data, const std::int64_t* ids, float* out,
                                 const SegmentShape& s, SegmentOp op) {
    if (s.segments * s.inner == 0) {
        return;
    }
    if (splits_rows(s)) {
        // Few outputs, many rows: fixed blocks of rows, each reducing into its own accumulators in
        // row order, merged in block order.
        const std::int64_t rows = segment_block_rows(s);
        const std::int64_t blocks = (s.rows + rows - 1) / rows;
        const auto outputs = static_cast<std::size_t>(s.segments * s.inner);
        std::vector<double> partial(static_cast<std::size_t>(blocks) * outputs, initial(op));
        parallel_for(blocks, 1, [&](std::int64_t b0, std::int64_t b1) {
            for (std::int64_t blk = b0; blk < b1; ++blk) {
                double* acc = partial.data() + static_cast<std::size_t>(blk) * outputs;
                const std::int64_t end = std::min(s.rows, (blk + 1) * rows);
                for (std::int64_t r = blk * rows; r < end; ++r) {
                    const float* row = data + r * s.inner;
                    double* dst = acc + ids[r] * s.inner;
                    for (std::int64_t c = 0; c < s.inner; ++c) {
                        accumulate(dst[c], static_cast<float>(row[c]), op);
                    }
                }
            }
        });
        for (std::size_t k = 0; k < outputs; ++k) {
            double acc = partial[k];
            for (std::int64_t blk = 1; blk < blocks; ++blk) {
                merge(acc, partial[static_cast<std::size_t>(blk) * outputs + k], op);
            }
            out[k] = static_cast<float>(acc);
        }
        return;
    }
    const Groups g = group_rows(ids, s);
    const std::int64_t items = item_count(s);
    const std::int64_t cost = std::max<std::int64_t>(1, s.rows / std::max<std::int64_t>(s.segments, 1)) *
                              std::min(s.inner, column_chunk);
    parallel_for(items, grain_for(min_piece_elements, cost), [&](std::int64_t b, std::int64_t e) {
        reduce_items(data, out, s, op, g, b, e);
    });
}

namespace {

// The sum's gradient: every row gets its segment's gradient row.
void gather_rows(const std::int64_t* ids, const float* grad, float* grad_data,
                 const SegmentShape& s, std::int64_t begin, std::int64_t end) {
    for (std::int64_t r = begin; r < end; ++r) {
        const float* src = grad + ids[r] * s.inner;
        std::copy(src, src + s.inner, grad_data + r * s.inner);
    }
}

// Max and min with few outputs: the number of elements equal to each result, counted in fixed
// blocks of rows (integers, so the order does not matter), then every row on its own.
void extreme_backward_by_rows(const float* data, const std::int64_t* ids, const float* out,
                              const float* grad, float* grad_data, const SegmentShape& s,
                              bool parallel) {
    const std::int64_t rows = segment_block_rows(s);
    const std::int64_t blocks = (s.rows + rows - 1) / rows;
    const auto outputs = static_cast<std::size_t>(s.segments * s.inner);
    std::vector<std::int64_t> partial(static_cast<std::size_t>(blocks) * outputs, 0);
    auto count_blocks = [&](std::int64_t b0, std::int64_t b1) {
        for (std::int64_t blk = b0; blk < b1; ++blk) {
            std::int64_t* ties = partial.data() + static_cast<std::size_t>(blk) * outputs;
            const std::int64_t end = std::min(s.rows, (blk + 1) * rows);
            for (std::int64_t r = blk * rows; r < end; ++r) {
                const std::int64_t k = ids[r] * s.inner;
                for (std::int64_t c = 0; c < s.inner; ++c) {
                    ties[k + c] += same_value(data[r * s.inner + c], out[k + c]) ? 1 : 0;
                }
            }
        }
    };
    if (parallel) {
        parallel_for(blocks, 1, count_blocks);
    } else {
        count_blocks(0, blocks);
    }
    std::vector<float> share(outputs);
    for (std::size_t k = 0; k < outputs; ++k) {
        std::int64_t ties = 0;
        for (std::int64_t blk = 0; blk < blocks; ++blk) {
            ties += partial[static_cast<std::size_t>(blk) * outputs + k];
        }
        share[k] = ties > 0 ? grad[k] / static_cast<float>(ties) : 0.0f;
    }
    auto write_rows = [&](std::int64_t b, std::int64_t e) {
        for (std::int64_t r = b; r < e; ++r) {
            const std::int64_t k = ids[r] * s.inner;
            for (std::int64_t c = 0; c < s.inner; ++c) {
                const std::int64_t at = r * s.inner + c;
                grad_data[at] = same_value(data[at], out[k + c]) ? share[static_cast<std::size_t>(k + c)]
                                                                 : 0.0f;
            }
        }
    };
    if (parallel) {
        parallel_for(s.rows, grain_for(min_piece_elements, s.inner), write_rows);
    } else {
        write_rows(0, s.rows);
    }
}

} // namespace

void segment_reduce_backward_f32_sequential(const float* data, const std::int64_t* ids,
                                            const float* out, const float* grad, float* grad_data,
                                            const SegmentShape& s, SegmentOp op) {
    if (op == SegmentOp::Sum) {
        gather_rows(ids, grad, grad_data, s, 0, s.rows);
        return;
    }
    if (op != SegmentOp::Prod && splits_rows(s)) {
        extreme_backward_by_rows(data, ids, out, grad, grad_data, s, false);
        return;
    }
    const Groups g = group_rows(ids, s);
    backward_items(data, out, grad, grad_data, s, op, g, 0, item_count(s));
}

void segment_reduce_backward_f32_parallel(const float* data, const std::int64_t* ids,
                                          const float* out, const float* grad, float* grad_data,
                                          const SegmentShape& s, SegmentOp op) {
    if (op == SegmentOp::Sum) {
        parallel_for(s.rows, grain_for(min_piece_elements, s.inner),
                     [&](std::int64_t b, std::int64_t e) {
                         gather_rows(ids, grad, grad_data, s, b, e);
                     });
        return;
    }
    if (op != SegmentOp::Prod && splits_rows(s)) {
        extreme_backward_by_rows(data, ids, out, grad, grad_data, s, true);
        return;
    }
    const Groups g = group_rows(ids, s);
    const std::int64_t cost = std::max<std::int64_t>(1, s.rows / std::max<std::int64_t>(s.segments, 1)) *
                              std::min(s.inner, column_chunk);
    parallel_for(item_count(s), grain_for(min_piece_elements, cost),
                 [&](std::int64_t b, std::int64_t e) {
                     backward_items(data, out, grad, grad_data, s, op, g, b, e);
                 });
}

bool segment_splits_rows(const SegmentShape& s) { return splits_rows(s); }

} // namespace mensurflow::cpu
