// CPU scatter-type kernels. Each target is owned by one task and combines its contributions in
// input order, so the sequential and parallel versions give the same bits.
#include "backends/cpu/ops/indexing/scatter.hpp"

#include "backends/cpu/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace mensurflow::cpu {

namespace {

// The least work one thread is given, in elements read or written (see movement/shape.cpp).
constexpr std::int64_t grain_elements = 1 << 15;

// Columns of the inner dimensions one task handles; a line task owns them for every index.
constexpr std::int64_t column_chunk = 256;

template <class Body>
void for_range(bool parallel, std::int64_t n, std::int64_t item_cost, Body&& body) {
    if (n <= 0) {
        return;
    }
    if (parallel) {
        parallel_for(n, grain_for(grain_elements, item_cost), body);
    } else {
        body(std::int64_t{0}, n);
    }
}

void copy_parallel(bool parallel, const float* x, float* out, std::int64_t n) {
    for_range(parallel, n, 1, [&](std::int64_t begin, std::int64_t end) {
        std::memcpy(out + begin, x + begin, static_cast<std::size_t>(end - begin) * sizeof(float));
    });
}

std::int64_t product(const std::int64_t* sizes, int begin, int end) {
    std::int64_t p = 1;
    for (int d = begin; d < end; ++d) {
        p *= sizes[d];
    }
    return p;
}

// Stable counting sort of `count` keys in [0, buckets): order lists the positions grouped by key,
// each group in position order; group a is order[first[a] .. first[a + 1]).
void group_by_key(const std::int64_t* keys, std::int64_t count, std::int64_t buckets,
                  std::vector<std::int64_t>& first, std::vector<std::int64_t>& order) {
    first.assign(static_cast<std::size_t>(buckets) + 1, 0);
    for (std::int64_t j = 0; j < count; ++j) {
        ++first[static_cast<std::size_t>(keys[j]) + 1];
    }
    std::partial_sum(first.begin(), first.end(), first.begin());
    std::vector<std::int64_t> next(first.begin(), first.end() - 1);
    order.resize(static_cast<std::size_t>(count));
    for (std::int64_t j = 0; j < count; ++j) {
        order[static_cast<std::size_t>(next[static_cast<std::size_t>(keys[j])]++)] = j;
    }
}

// ---- index_add ---------------------------------------------------------------------------------

void index_add(bool parallel, const float* g, const std::int64_t* idx, float* out,
               std::int64_t outer, std::int64_t axis, std::int64_t count, std::int64_t inner) {
    const std::int64_t chunks = (inner + column_chunk - 1) / column_chunk;
    if (outer * chunks >= 32 || count < 2) {
        // One task per (outer, column chunk): zero its part of the output, then add the gradient
        // rows in index order.
        for_range(parallel, outer * chunks, (axis + count) * std::min(inner, column_chunk),
                  [&](std::int64_t begin, std::int64_t end) {
                      for (std::int64_t task = begin; task < end; ++task) {
                          const std::int64_t o = task / chunks;
                          const std::int64_t col0 = task % chunks * column_chunk;
                          const std::int64_t cols = std::min(column_chunk, inner - col0);
                          float* dst = out + o * axis * inner + col0;
                          for (std::int64_t a = 0; a < axis; ++a) {
                              std::fill(dst + a * inner, dst + a * inner + cols, 0.0f);
                          }
                          const float* src = g + o * count * inner + col0;
                          for (std::int64_t j = 0; j < count; ++j) {
                              float* d = dst + idx[j] * inner;
                              const float* s = src + j * inner;
                              for (std::int64_t k = 0; k < cols; ++k) {
                                  d[k] += s[k];
                              }
                          }
                      }
                  });
        return;
    }
    // Few output lines (an embedding-like axis 0): group the indices by target row once, then let
    // tasks own ranges of target rows. Each row still adds its gradients in index order.
    std::vector<std::int64_t> first, order;
    group_by_key(idx, count, axis, first, order);
    const std::int64_t per_row = (count + axis - 1) / std::max<std::int64_t>(axis, 1) + 1;
    for_range(parallel, outer * axis, per_row * inner, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t task = begin; task < end; ++task) {
            const std::int64_t o = task / axis;
            const std::int64_t a = task % axis;
            float* d = out + (o * axis + a) * inner;
            std::fill(d, d + inner, 0.0f);
            for (std::int64_t p = first[static_cast<std::size_t>(a)];
                 p < first[static_cast<std::size_t>(a) + 1]; ++p) {
                const float* s = g + (o * count + order[static_cast<std::size_t>(p)]) * inner;
                for (std::int64_t k = 0; k < inner; ++k) {
                    d[k] += s[k];
                }
            }
        }
    });
}

// ---- gather_rows -------------------------------------------------------------------------------

void gather_rows(bool parallel, const float* x, const std::int64_t* rows_of, float* out,
                 std::int64_t count, std::int64_t inner) {
    if (count == 0 || inner == 0) {
        return;
    }
    if (inner == 1) {
        for_range(parallel, count, 1, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t j = begin; j < end; ++j) {
                out[j] = x[rows_of[j]];
            }
        });
        return;
    }
    // A task is one piece of at most `piece` elements of one output row.
    constexpr std::int64_t piece = 1 << 14;
    const std::int64_t pieces = (inner + piece - 1) / piece;
    for_range(parallel, count * pieces, std::min(piece, inner),
              [&](std::int64_t begin, std::int64_t end) {
                  for (std::int64_t task = begin; task < end; ++task) {
                      const std::int64_t j = task / pieces;
                      const std::int64_t lo = task % pieces * piece;
                      const std::int64_t length = std::min(piece, inner - lo);
                      std::memcpy(out + j * inner + lo, x + rows_of[j] * inner + lo,
                                  static_cast<std::size_t>(length) * sizeof(float));
                  }
              });
}

// ---- strided_add -------------------------------------------------------------------------------

// Whether two positions of the view can reach one element. Sorted by stride, the dimensions longer
// than 1 cannot overlap when each stride is larger than the furthest offset the smaller ones reach.
// (A few layouts that do not overlap fail this test too; they just take the grouping path.)
bool overlaps(const std::int64_t* shape, const std::int64_t* strides, int ndim) {
    std::vector<std::pair<std::int64_t, std::int64_t>> dims; // (stride, size)
    for (int d = 0; d < ndim; ++d) {
        if (shape[d] > 1) {
            dims.emplace_back(strides[d], shape[d]);
        }
    }
    std::sort(dims.begin(), dims.end());
    std::int64_t reach = 0;
    for (const auto& [stride, size] : dims) {
        if (stride <= reach) {
            return true;
        }
        reach += (size - 1) * stride;
    }
    return false;
}

// Offset of row-major position `linear` of the first `walked` dimensions.
std::int64_t strided_offset(std::int64_t linear, const std::int64_t* shape,
                            const std::int64_t* strides, int walked) {
    std::int64_t offset = 0;
    for (int d = walked - 1; d >= 0; --d) {
        offset += linear % shape[d] * strides[d];
        linear /= shape[d];
    }
    return offset;
}

// The overlapping path sorts the rows of the last dimension by the chunks of targets they touch
// (few buckets, so the counts stay in cache) instead of sorting every position by target.
constexpr std::int64_t target_chunk = 1 << 14;   // targets per chunk (64 KB of float sums)
constexpr std::int64_t block_elements = 1 << 16; // elements per counting block of rows

void strided_add(bool parallel, const float* g, float* out, std::int64_t n, std::int64_t offset,
                 const std::int64_t* shape, const std::int64_t* strides, int ndim) {
    const std::int64_t count = product(shape, 0, ndim);
    const int walked = ndim > 0 ? ndim - 1 : 0;
    const std::int64_t row = ndim > 0 ? shape[ndim - 1] : 1;
    const std::int64_t step = ndim > 0 ? strides[ndim - 1] : 0;
    if (count == 0 || !overlaps(shape, strides, ndim)) {
        for_range(parallel, n, 1, [&](std::int64_t begin, std::int64_t end) {
            std::fill(out + begin, out + end, 0.0f);
        });
        if (count == 0) {
            return;
        }
        // Every target once: rows of the last dimension, a memcpy when its stride is 1.
        for_range(parallel, count / row, row, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t r = begin; r < end; ++r) {
                const float* src = g + r * row;
                float* dst = out + offset + strided_offset(r, shape, strides, walked);
                if (step == 1) {
                    std::memcpy(dst, src, static_cast<std::size_t>(row) * sizeof(float));
                } else {
                    for (std::int64_t k = 0; k < row; ++k) {
                        dst[k * step] = src[k];
                    }
                }
            }
        });
        return;
    }
    // Overlapping. Row r of the last dimension reads targets base_r + k * step, k in [0, row), so it
    // touches the target chunks from base_r / target_chunk to (base_r + (row - 1) * step) /
    // target_chunk. A stable counting sort over fixed blocks of rows lists, for every chunk, the rows
    // that touch it in row order; then one task per chunk adds the part of each row that falls into
    // the chunk. Every target thus adds its contributions in row-major order (rows ascending, then
    // k), the order of the sequential definition, at any thread count.
    const std::int64_t rows = count / row;
    const std::int64_t chunks = (n + target_chunk - 1) / target_chunk;
    const std::int64_t rows_per_block = std::max<std::int64_t>(1, block_elements / row);
    const std::int64_t blocks = (rows + rows_per_block - 1) / rows_per_block;
    const std::int64_t span = (row - 1) * step;
    auto base_of = [&](std::int64_t r) {
        return offset + strided_offset(r, shape, strides, walked);
    };
    std::vector<std::int64_t> slot(static_cast<std::size_t>(blocks * chunks), 0);
    for_range(parallel, blocks, rows_per_block * row, [&](std::int64_t b0, std::int64_t b1) {
        for (std::int64_t b = b0; b < b1; ++b) {
            std::int64_t* histogram = slot.data() + b * chunks;
            for (std::int64_t r = b * rows_per_block, e = std::min(rows, r + rows_per_block); r < e;
                 ++r) {
                const std::int64_t base = base_of(r);
                for (std::int64_t c = base / target_chunk; c <= (base + span) / target_chunk; ++c) {
                    ++histogram[c];
                }
            }
        }
    });
    std::vector<std::int64_t> chunk_start(static_cast<std::size_t>(chunks) + 1, 0);
    std::int64_t running = 0;
    for (std::int64_t c = 0; c < chunks; ++c) {
        chunk_start[static_cast<std::size_t>(c)] = running;
        for (std::int64_t b = 0; b < blocks; ++b) {
            std::int64_t& entry = slot[static_cast<std::size_t>(b * chunks + c)];
            const std::int64_t touching = entry;
            entry = running;
            running += touching;
        }
    }
    chunk_start[static_cast<std::size_t>(chunks)] = running;
    std::vector<std::int64_t> listed(static_cast<std::size_t>(running));
    for_range(parallel, blocks, rows_per_block * row, [&](std::int64_t b0, std::int64_t b1) {
        for (std::int64_t b = b0; b < b1; ++b) {
            std::int64_t* next = slot.data() + b * chunks;
            for (std::int64_t r = b * rows_per_block, e = std::min(rows, r + rows_per_block); r < e;
                 ++r) {
                const std::int64_t base = base_of(r);
                for (std::int64_t c = base / target_chunk; c <= (base + span) / target_chunk; ++c) {
                    listed[static_cast<std::size_t>(next[c]++)] = r;
                }
            }
        }
    });
    const std::int64_t per_chunk = 1 + (running * row) / std::max<std::int64_t>(chunks, 1);
    for_range(parallel, chunks, per_chunk, [&](std::int64_t c0, std::int64_t c1) {
        std::vector<float> sums(static_cast<std::size_t>(target_chunk));
        for (std::int64_t c = c0; c < c1; ++c) {
            const std::int64_t t0 = c * target_chunk;
            const std::int64_t t1 = std::min(n, t0 + target_chunk);
            std::fill(sums.begin(), sums.end(), 0.0f);
            float* acc = sums.data() - t0; // acc[t] for t in [t0, t1)
            for (std::int64_t e = chunk_start[static_cast<std::size_t>(c)];
                 e < chunk_start[static_cast<std::size_t>(c) + 1]; ++e) {
                const std::int64_t r = listed[static_cast<std::size_t>(e)];
                const std::int64_t base = base_of(r);
                const float* src = g + r * row;
                if (step == 0) { // every element of the row reads base
                    for (std::int64_t k = 0; k < row; ++k) {
                        acc[base] += src[k];
                    }
                    continue;
                }
                // The k with t0 <= base + k * step < t1.
                const std::int64_t k0 = base >= t0 ? 0 : (t0 - base + step - 1) / step;
                const std::int64_t k1 = std::min(row, (t1 - base + step - 1) / step);
                if (step == 1) {
                    float* dst = acc + base;
                    for (std::int64_t k = k0; k < k1; ++k) {
                        dst[k] += src[k];
                    }
                } else {
                    for (std::int64_t k = k0; k < k1; ++k) {
                        acc[base + k * step] += src[k];
                    }
                }
            }
            std::copy(sums.begin(), sums.begin() + (t1 - t0), out + t0);
        }
    });
}

// ---- scatter -----------------------------------------------------------------------------------

template <ScatterReduce R> float identity() {
    if constexpr (R == ScatterReduce::Prod) {
        return 1.0f;
    } else if constexpr (R == ScatterReduce::Amax) {
        return -std::numeric_limits<float>::infinity();
    } else if constexpr (R == ScatterReduce::Amin) {
        return std::numeric_limits<float>::infinity();
    } else {
        return 0.0f;
    }
}

template <ScatterReduce R> void combine(float& target, float value) {
    if constexpr (R == ScatterReduce::Assign) {
        target = value;
    } else if constexpr (R == ScatterReduce::Sum || R == ScatterReduce::Mean) {
        target += value;
    } else if constexpr (R == ScatterReduce::Prod) {
        target *= value;
    } else if constexpr (R == ScatterReduce::Amax) {
        if (value > target || std::isnan(value)) {
            target = std::isnan(target) ? target : value;
        }
    } else {
        if (value < target || std::isnan(value)) {
            target = std::isnan(target) ? target : value;
        }
    }
}

// Offsets, in a contiguous tensor of `sizes`, of the positions of dimensions [begin, end) of the
// index tensor in row-major order (the index tensor may be smaller than the tensor it addresses).
std::vector<std::int64_t> offsets_of(const std::int64_t* index_shape, const std::int64_t* sizes,
                                     int begin, int end, int ndim) {
    std::vector<std::int64_t> stride(static_cast<std::size_t>(ndim), 1);
    for (int d = ndim - 2; d >= 0; --d) {
        stride[static_cast<std::size_t>(d)] =
            stride[static_cast<std::size_t>(d) + 1] * sizes[d + 1];
    }
    const std::int64_t n = product(index_shape, begin, end);
    std::vector<std::int64_t> offsets(static_cast<std::size_t>(n));
    for (std::int64_t p = 0; p < n; ++p) {
        std::int64_t offset = 0;
        for (std::int64_t rest = p, d = end - 1; d >= begin; --d) {
            offset += rest % index_shape[d] * stride[static_cast<std::size_t>(d)];
            rest /= index_shape[d];
        }
        offsets[static_cast<std::size_t>(p)] = offset;
    }
    return offsets;
}

template <ScatterReduce R>
void scatter_typed(bool parallel, const std::int64_t* index, const float* src, float* out,
                   const ScatterShape& s, bool include_self) {
    const int axis = s.axis;
    const std::int64_t outer = product(s.index_shape, 0, axis);
    const std::int64_t count = s.index_shape[axis];
    const std::int64_t inner = product(s.index_shape, axis + 1, s.ndim);
    if (outer * count * inner == 0) {
        return;
    }
    const auto out_outer = offsets_of(s.index_shape, s.out_shape, 0, axis, s.ndim);
    const auto out_inner = offsets_of(s.index_shape, s.out_shape, axis + 1, s.ndim, s.ndim);
    const auto src_outer = offsets_of(s.index_shape, s.src_shape, 0, axis, s.ndim);
    const auto src_inner = offsets_of(s.index_shape, s.src_shape, axis + 1, s.ndim, s.ndim);
    const std::int64_t out_step = product(s.out_shape, axis + 1, s.ndim); // along the axis
    const std::int64_t src_step = product(s.src_shape, axis + 1, s.ndim);
    const bool reset = !include_self && R != ScatterReduce::Assign;
    const std::int64_t total = product(s.out_shape, 0, s.ndim);
    std::vector<std::int32_t> counts(R == ScatterReduce::Mean ? static_cast<std::size_t>(total)
                                                              : 0);

    if (inner == 1) {
        // The common case of a scatter along the last indexed dimension: one line per row, with
        // no inner columns to look up.
        for_range(parallel, outer, count, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t o = begin; o < end; ++o) {
                const std::int64_t* idx = index + o * count;
                const std::int64_t base = out_outer[static_cast<std::size_t>(o)];
                float* out_row = out + base;
                const float* src_row = src + src_outer[static_cast<std::size_t>(o)];
                if (reset) {
                    for (std::int64_t j = 0; j < count; ++j) {
                        out_row[idx[j] * out_step] = identity<R>();
                    }
                }
                for (std::int64_t j = 0; j < count; ++j) {
                    combine<R>(out_row[idx[j] * out_step], src_row[j * src_step]);
                    if constexpr (R == ScatterReduce::Mean) {
                        ++counts[static_cast<std::size_t>(base + idx[j] * out_step)];
                    }
                }
            }
        });
    } else {
        // Line (o, columns): the index elements index[o, :, columns]. Their targets differ from
        // those of every other line, so a task owns its targets. First the targets it touches are
        // reset to the identity (without include_self), then the contributions are combined in
        // index order.
        const std::int64_t chunks = (inner + column_chunk - 1) / column_chunk;
        for_range(
            parallel, outer * chunks, count * std::min(inner, column_chunk),
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t task = begin; task < end; ++task) {
                    const std::int64_t o = task / chunks;
                    const std::int64_t col0 = task % chunks * column_chunk;
                    const std::int64_t col1 = std::min(inner, col0 + column_chunk);
                    const std::int64_t* idx = index + o * count * inner;
                    float* out_base = out + out_outer[static_cast<std::size_t>(o)];
                    const float* src_base = src + src_outer[static_cast<std::size_t>(o)];
                    if (reset) {
                        for (std::int64_t j = 0; j < count; ++j) {
                            for (std::int64_t i = col0; i < col1; ++i) {
                                out_base[idx[j * inner + i] * out_step +
                                         out_inner[static_cast<std::size_t>(i)]] = identity<R>();
                            }
                        }
                    }
                    for (std::int64_t j = 0; j < count; ++j) {
                        for (std::int64_t i = col0; i < col1; ++i) {
                            const std::int64_t target = out_outer[static_cast<std::size_t>(o)] +
                                                        idx[j * inner + i] * out_step +
                                                        out_inner[static_cast<std::size_t>(i)];
                            combine<R>(
                                out[target],
                                src_base[j * src_step + src_inner[static_cast<std::size_t>(i)]]);
                            if constexpr (R == ScatterReduce::Mean) {
                                ++counts[static_cast<std::size_t>(target)];
                            }
                        }
                    }
                }
            });
    }
    if constexpr (R == ScatterReduce::Mean) {
        const int self = include_self ? 1 : 0;
        for_range(parallel, total, 1, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t p = begin; p < end; ++p) {
                const std::int32_t c = counts[static_cast<std::size_t>(p)];
                if (c > 0) {
                    out[p] /= static_cast<float>(c + self);
                }
            }
        });
    }
}

void scatter(bool parallel, const float* x, const std::int64_t* index, const float* src, float* out,
             const ScatterShape& s, ScatterReduce reduce, bool include_self) {
    const std::int64_t total = product(s.out_shape, 0, s.ndim);
    if (x != nullptr) {
        copy_parallel(parallel, x, out, total);
    } else {
        for_range(parallel, total, 1, [&](std::int64_t begin, std::int64_t end) {
            std::fill(out + begin, out + end, 0.0f);
        });
    }
    switch (reduce) {
    case ScatterReduce::Assign:
        return scatter_typed<ScatterReduce::Assign>(parallel, index, src, out, s, include_self);
    case ScatterReduce::Sum:
        return scatter_typed<ScatterReduce::Sum>(parallel, index, src, out, s, include_self);
    case ScatterReduce::Prod:
        return scatter_typed<ScatterReduce::Prod>(parallel, index, src, out, s, include_self);
    case ScatterReduce::Mean:
        return scatter_typed<ScatterReduce::Mean>(parallel, index, src, out, s, include_self);
    case ScatterReduce::Amax:
        return scatter_typed<ScatterReduce::Amax>(parallel, index, src, out, s, include_self);
    case ScatterReduce::Amin:
        return scatter_typed<ScatterReduce::Amin>(parallel, index, src, out, s, include_self);
    }
}

// ---- index_put ---------------------------------------------------------------------------------

void index_put(bool parallel, const float* x, const std::int64_t* rows_of, const float* values,
               float* out, std::int64_t rows, std::int64_t count, std::int64_t inner,
               bool accumulate) {
    copy_parallel(parallel, x, out, rows * inner);
    if (count == 0 || inner == 0) {
        return;
    }
    // Group the value rows by target row (stable, so each group is in input order); a task owns
    // one group's target row, or a column chunk of it. A counting sort when the rows are few
    // enough to count, a stable comparison sort otherwise.
    std::vector<std::int64_t> order;
    std::vector<std::int64_t> group_start;
    if (rows <= std::max<std::int64_t>(4 * count, 1 << 20)) {
        std::vector<std::int64_t> first;
        group_by_key(rows_of, count, rows, first, order);
        for (std::int64_t r = 0; r < rows; ++r) {
            if (first[static_cast<std::size_t>(r)] < first[static_cast<std::size_t>(r) + 1]) {
                group_start.push_back(first[static_cast<std::size_t>(r)]);
            }
        }
    } else {
        order.resize(static_cast<std::size_t>(count));
        std::iota(order.begin(), order.end(), std::int64_t{0});
        std::stable_sort(order.begin(), order.end(), [rows_of](std::int64_t a, std::int64_t b) {
            return rows_of[a] < rows_of[b];
        });
        group_start.push_back(0);
        for (std::int64_t p = 1; p < count; ++p) {
            if (rows_of[order[static_cast<std::size_t>(p)]] !=
                rows_of[order[static_cast<std::size_t>(p) - 1]]) {
                group_start.push_back(p);
            }
        }
    }
    group_start.push_back(count);
    const auto groups = static_cast<std::int64_t>(group_start.size()) - 1;
    const std::int64_t chunks = (inner + column_chunk - 1) / column_chunk;
    const std::int64_t per_group = (count + groups - 1) / groups;
    for_range(parallel, groups * chunks, per_group * std::min(inner, column_chunk),
              [&](std::int64_t begin, std::int64_t end) {
                  for (std::int64_t task = begin; task < end; ++task) {
                      const auto g = static_cast<std::size_t>(task / chunks);
                      const std::int64_t col0 = task % chunks * column_chunk;
                      const std::int64_t cols = std::min(column_chunk, inner - col0);
                      const std::int64_t first = group_start[g];
                      const std::int64_t last = group_start[g + 1];
                      float* d =
                          out + rows_of[order[static_cast<std::size_t>(first)]] * inner + col0;
                      if (!accumulate) {
                          const float* s =
                              values + order[static_cast<std::size_t>(last) - 1] * inner + col0;
                          std::memcpy(d, s, static_cast<std::size_t>(cols) * sizeof(float));
                          continue;
                      }
                      for (std::int64_t p = first; p < last; ++p) {
                          const float* s =
                              values + order[static_cast<std::size_t>(p)] * inner + col0;
                          for (std::int64_t k = 0; k < cols; ++k) {
                              d[k] += s[k];
                          }
                      }
                  }
              });
}

// ---- dynamic output size -----------------------------------------------------------------------

inline bool selected(std::uint8_t m) { return m != 0; }

inline bool selected(float v) { return v != 0.0f || std::isnan(v); }

template <typename T>
void count_selected(bool parallel, const T* mask, std::int64_t n, std::int64_t* offsets) {
    const std::int64_t blocks = mask_blocks(n);
    offsets[0] = 0;
    for_range(parallel, blocks, mask_block, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t b = begin; b < end; ++b) {
            std::int64_t c = 0;
            for (std::int64_t i = b * mask_block, e = std::min(n, i + mask_block); i < e; ++i) {
                c += selected(mask[i]) ? 1 : 0;
            }
            offsets[b + 1] = c;
        }
    });
    for (std::int64_t b = 0; b < blocks; ++b) {
        offsets[b + 1] += offsets[b];
    }
}

void masked_select(bool parallel, const float* x, const std::uint8_t* mask,
                   const std::int64_t* offsets, float* out, std::int64_t n) {
    for_range(parallel, mask_blocks(n), mask_block, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t b = begin; b < end; ++b) {
            float* dst = out + offsets[b];
            for (std::int64_t i = b * mask_block, e = std::min(n, i + mask_block); i < e; ++i) {
                if (mask[i] != 0) {
                    *dst++ = x[i];
                }
            }
        }
    });
}

void masked_scatter(bool parallel, const float* x, const std::uint8_t* mask, const float* source,
                    const std::int64_t* offsets, float* out, std::int64_t n) {
    for_range(parallel, mask_blocks(n), mask_block, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t b = begin; b < end; ++b) {
            const float* next = source + offsets[b];
            for (std::int64_t i = b * mask_block, e = std::min(n, i + mask_block); i < e; ++i) {
                out[i] = mask[i] != 0 ? *next++ : x[i];
            }
        }
    });
}

// ndim >= 1 (a 0-d tensor has no coordinates to write, so the op does not call this).
template <typename T>
void nonzero(bool parallel, const T* mask, const std::int64_t* shape, int ndim,
             const std::int64_t* offsets, std::int64_t* out) {
    const std::int64_t n = product(shape, 0, ndim);
    const int last = ndim - 1;
    const std::int64_t width = shape[last];
    for_range(parallel, mask_blocks(n), mask_block, [&](std::int64_t begin, std::int64_t end) {
        std::vector<std::int64_t> coordinate(static_cast<std::size_t>(ndim));
        for (std::int64_t b = begin; b < end; ++b) {
            std::int64_t* dst = out + offsets[b] * ndim;
            const std::int64_t first = b * mask_block;
            const std::int64_t stop = std::min(n, first + mask_block);
            for (std::int64_t rest = first, d = last; d >= 0; --d) {
                coordinate[static_cast<std::size_t>(d)] = rest % shape[d];
                rest /= shape[d];
            }
            // Row by row along the last dimension: the leading coordinates are fixed within a row,
            // so a selected element writes them and its column.
            for (std::int64_t i = first; i < stop;) {
                const std::int64_t row_start = i - coordinate[static_cast<std::size_t>(last)];
                const std::int64_t row_stop = std::min(stop, row_start + width);
                for (; i < row_stop; ++i) {
                    if (selected(mask[i])) {
                        std::copy(coordinate.begin(), coordinate.end() - 1, dst);
                        dst[last] = i - row_start;
                        dst += ndim;
                    }
                }
                coordinate[static_cast<std::size_t>(last)] = 0;
                for (int d = last - 1; d >= 0; --d) {
                    if (++coordinate[static_cast<std::size_t>(d)] < shape[d]) {
                        break;
                    }
                    coordinate[static_cast<std::size_t>(d)] = 0;
                }
            }
        }
    });
}

// ---- unique ------------------------------------------------------------------------------------

// Sorted position i starts a run unless it equals the value before it (a NaN never does).
inline bool run_start(const float* sorted, std::int64_t i) {
    return i == 0 || !(sorted[i] == sorted[i - 1]);
}

void count_unique(bool parallel, const float* sorted, std::int64_t n, std::int64_t* offsets) {
    const std::int64_t blocks = mask_blocks(n);
    offsets[0] = 0;
    for_range(parallel, blocks, mask_block, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t b = begin; b < end; ++b) {
            std::int64_t c = 0;
            for (std::int64_t i = b * mask_block, e = std::min(n, i + mask_block); i < e; ++i) {
                c += run_start(sorted, i) ? 1 : 0;
            }
            offsets[b + 1] = c;
        }
    });
    for (std::int64_t b = 0; b < blocks; ++b) {
        offsets[b + 1] += offsets[b];
    }
}

void unique(bool parallel, const float* sorted, const std::int64_t* order,
            const std::int64_t* offsets, std::int64_t n, float* values, std::int64_t* inverse,
            std::int64_t* counts) {
    const std::int64_t blocks = mask_blocks(n);
    const std::int64_t total = offsets[blocks];
    // starts[k]: the sorted position where run k begins; starts[total] = n closes the last run.
    std::vector<std::int64_t> starts(static_cast<std::size_t>(total) + 1);
    starts[static_cast<std::size_t>(total)] = n;
    for_range(parallel, blocks, mask_block, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t b = begin; b < end; ++b) {
            std::int64_t run = offsets[b] - 1; // the run of the value before the block
            for (std::int64_t i = b * mask_block, e = std::min(n, i + mask_block); i < e; ++i) {
                if (run_start(sorted, i)) {
                    ++run;
                    values[run] = sorted[i];
                    starts[static_cast<std::size_t>(run)] = i;
                }
                inverse[order[i]] = run;
            }
        }
    });
    for_range(parallel, total, 1, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t k = begin; k < end; ++k) {
            counts[k] =
                starts[static_cast<std::size_t>(k) + 1] - starts[static_cast<std::size_t>(k)];
        }
    });
}

// ---- hardmax -----------------------------------------------------------------------------------

void hardmax(bool parallel, const float* x, float* out, std::int64_t outer, std::int64_t length,
             std::int64_t inner) {
    if (inner == 1) {
        // Along the last axis: one contiguous row per line. !(v <= best) is true for a larger
        // value or a NaN; the first NaN ends the scan, since nothing beats it.
        for_range(parallel, outer, length, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t o = begin; o < end; ++o) {
                const float* row = x + o * length;
                std::int64_t where = 0;
                float best = row[0];
                for (std::int64_t r = 1; r < length && !std::isnan(best); ++r) {
                    if (!(row[r] <= best)) {
                        best = row[r];
                        where = r;
                    }
                }
                float* dst = out + o * length;
                std::fill(dst, dst + length, 0.0f);
                dst[where] = 1.0f;
            }
        });
        return;
    }
    const std::int64_t chunks = (inner + column_chunk - 1) / column_chunk;
    for_range(parallel, outer * chunks, length * std::min(inner, column_chunk),
              [&](std::int64_t begin, std::int64_t end) {
                  float best[column_chunk];
                  std::int64_t where[column_chunk];
                  for (std::int64_t task = begin; task < end; ++task) {
                      const std::int64_t o = task / chunks;
                      const std::int64_t col0 = task % chunks * column_chunk;
                      const std::int64_t cols = std::min(column_chunk, inner - col0);
                      const float* line = x + o * length * inner + col0;
                      float* dst = out + o * length * inner + col0;
                      for (std::int64_t k = 0; k < cols; ++k) {
                          best[k] = line[k];
                          where[k] = 0;
                      }
                      for (std::int64_t r = 1; r < length; ++r) {
                          const float* v = line + r * inner;
                          for (std::int64_t k = 0; k < cols; ++k) {
                              // A NaN already chosen stays; a new NaN or a larger value replaces.
                              if (!std::isnan(best[k]) && (v[k] > best[k] || std::isnan(v[k]))) {
                                  best[k] = v[k];
                                  where[k] = r;
                              }
                          }
                      }
                      for (std::int64_t r = 0; r < length; ++r) {
                          std::fill(dst + r * inner, dst + r * inner + cols, 0.0f);
                      }
                      for (std::int64_t k = 0; k < cols; ++k) {
                          dst[where[k] * inner + k] = 1.0f;
                      }
                  }
              });
}

} // namespace

void index_add_f32_sequential(const float* gradient, const std::int64_t* indices, float* out,
                              std::int64_t outer, std::int64_t axis, std::int64_t count,
                              std::int64_t inner) {
    index_add(false, gradient, indices, out, outer, axis, count, inner);
}

void index_add_f32_parallel(const float* gradient, const std::int64_t* indices, float* out,
                            std::int64_t outer, std::int64_t axis, std::int64_t count,
                            std::int64_t inner) {
    index_add(true, gradient, indices, out, outer, axis, count, inner);
}

void gather_rows_f32_sequential(const float* x, const std::int64_t* rows_of, float* out,
                                std::int64_t count, std::int64_t inner) {
    gather_rows(false, x, rows_of, out, count, inner);
}

void gather_rows_f32_parallel(const float* x, const std::int64_t* rows_of, float* out,
                              std::int64_t count, std::int64_t inner) {
    gather_rows(true, x, rows_of, out, count, inner);
}

void strided_add_f32_sequential(const float* gradient, float* out, std::int64_t n,
                                std::int64_t offset, const std::int64_t* shape,
                                const std::int64_t* strides, int ndim) {
    strided_add(false, gradient, out, n, offset, shape, strides, ndim);
}

void strided_add_f32_parallel(const float* gradient, float* out, std::int64_t n,
                              std::int64_t offset, const std::int64_t* shape,
                              const std::int64_t* strides, int ndim) {
    strided_add(true, gradient, out, n, offset, shape, strides, ndim);
}

void scatter_f32_sequential(const float* x, const std::int64_t* index, const float* src, float* out,
                            const ScatterShape& shape, ScatterReduce reduce, bool include_self) {
    scatter(false, x, index, src, out, shape, reduce, include_self);
}

void scatter_f32_parallel(const float* x, const std::int64_t* index, const float* src, float* out,
                          const ScatterShape& shape, ScatterReduce reduce, bool include_self) {
    scatter(true, x, index, src, out, shape, reduce, include_self);
}

void index_put_f32_sequential(const float* x, const std::int64_t* rows_of, const float* values,
                              float* out, std::int64_t rows, std::int64_t count, std::int64_t inner,
                              bool accumulate) {
    index_put(false, x, rows_of, values, out, rows, count, inner, accumulate);
}

void index_put_f32_parallel(const float* x, const std::int64_t* rows_of, const float* values,
                            float* out, std::int64_t rows, std::int64_t count, std::int64_t inner,
                            bool accumulate) {
    index_put(true, x, rows_of, values, out, rows, count, inner, accumulate);
}

void count_selected_u8_sequential(const std::uint8_t* mask, std::int64_t n, std::int64_t* offsets) {
    count_selected(false, mask, n, offsets);
}

void count_selected_u8_parallel(const std::uint8_t* mask, std::int64_t n, std::int64_t* offsets) {
    count_selected(true, mask, n, offsets);
}

void count_selected_f32_sequential(const float* x, std::int64_t n, std::int64_t* offsets) {
    count_selected(false, x, n, offsets);
}

void count_selected_f32_parallel(const float* x, std::int64_t n, std::int64_t* offsets) {
    count_selected(true, x, n, offsets);
}

void masked_select_f32_sequential(const float* x, const std::uint8_t* mask,
                                  const std::int64_t* offsets, float* out, std::int64_t n) {
    masked_select(false, x, mask, offsets, out, n);
}

void masked_select_f32_parallel(const float* x, const std::uint8_t* mask,
                                const std::int64_t* offsets, float* out, std::int64_t n) {
    masked_select(true, x, mask, offsets, out, n);
}

void masked_scatter_f32_sequential(const float* x, const std::uint8_t* mask, const float* source,
                                   const std::int64_t* offsets, float* out, std::int64_t n) {
    masked_scatter(false, x, mask, source, offsets, out, n);
}

void masked_scatter_f32_parallel(const float* x, const std::uint8_t* mask, const float* source,
                                 const std::int64_t* offsets, float* out, std::int64_t n) {
    masked_scatter(true, x, mask, source, offsets, out, n);
}

void nonzero_u8_sequential(const std::uint8_t* mask, const std::int64_t* shape, int ndim,
                           const std::int64_t* offsets, std::int64_t* out) {
    nonzero(false, mask, shape, ndim, offsets, out);
}

void nonzero_u8_parallel(const std::uint8_t* mask, const std::int64_t* shape, int ndim,
                         const std::int64_t* offsets, std::int64_t* out) {
    nonzero(true, mask, shape, ndim, offsets, out);
}

void nonzero_f32_sequential(const float* x, const std::int64_t* shape, int ndim,
                            const std::int64_t* offsets, std::int64_t* out) {
    nonzero(false, x, shape, ndim, offsets, out);
}

void nonzero_f32_parallel(const float* x, const std::int64_t* shape, int ndim,
                          const std::int64_t* offsets, std::int64_t* out) {
    nonzero(true, x, shape, ndim, offsets, out);
}

void count_unique_f32_sequential(const float* sorted, std::int64_t n, std::int64_t* offsets) {
    count_unique(false, sorted, n, offsets);
}

void count_unique_f32_parallel(const float* sorted, std::int64_t n, std::int64_t* offsets) {
    count_unique(true, sorted, n, offsets);
}

void unique_f32_sequential(const float* sorted, const std::int64_t* order,
                           const std::int64_t* offsets, std::int64_t n, float* values,
                           std::int64_t* inverse, std::int64_t* counts) {
    unique(false, sorted, order, offsets, n, values, inverse, counts);
}

void unique_f32_parallel(const float* sorted, const std::int64_t* order,
                         const std::int64_t* offsets, std::int64_t n, float* values,
                         std::int64_t* inverse, std::int64_t* counts) {
    unique(true, sorted, order, offsets, n, values, inverse, counts);
}

void hardmax_f32_sequential(const float* x, float* out, std::int64_t outer, std::int64_t length,
                            std::int64_t inner) {
    hardmax(false, x, out, outer, length, inner);
}

void hardmax_f32_parallel(const float* x, float* out, std::int64_t outer, std::int64_t length,
                          std::int64_t inner) {
    hardmax(true, x, out, outer, length, inner);
}

} // namespace mensurflow::cpu
