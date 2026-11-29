// CPU shape kernels: remapping copies, triangles, writes into strided views, sum_to_shape, arange.
#include "backends/cpu/ops/movement/shape.hpp"

#include "backends/cpu/parallel.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

namespace mensurflow::cpu {

namespace {

// The least work one thread is given, in elements copied or added. A thread finishes 32K floats
// (128 KB) in about 10 us, the same order as waking the pool, so smaller pieces would not pay.
constexpr std::int64_t grain_elements = 1 << 15;

// The loop of every kernel: body(begin, end) over [0, n), on the calling thread or split across
// threads. Bodies write only their own items, so both orders give the same bits.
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

std::int64_t product(const std::int64_t* sizes, int begin, int end) {
    std::int64_t p = 1;
    for (int d = begin; d < end; ++d) {
        p *= sizes[d];
    }
    return p;
}

void copy_blocks(const float* src, float* dst, std::int64_t count) {
    std::memcpy(dst, src, static_cast<std::size_t>(count) * sizeof(float));
}

// ---- remap -----------------------------------------------------------------------------------

// A stretch of the last mapped dimension: `length` output blocks from `dst` on read input blocks
// src, src + step, src + 2 * step, ... (step +1, -1 or 0).
struct Run {
    std::int64_t dst, src, length, step;
};

std::vector<Run> runs_of(const std::int64_t* map, std::int64_t n) {
    std::vector<Run> runs;
    for (std::int64_t j = 0; j < n;) {
        Run run{j, map[j], 1, 1};
        if (j + 1 < n) {
            const std::int64_t step = map[j + 1] - map[j];
            if (step >= -1 && step <= 1) {
                run.step = step;
                while (j + run.length < n &&
                       map[j + run.length] - map[j + run.length - 1] == step) {
                    ++run.length;
                }
            }
        }
        runs.push_back(run);
        j += run.length;
    }
    return runs;
}

void remap(bool parallel, const float* x, float* out, const Remap& r) {
    const int last = r.ndim - 1;
    const std::int64_t rows = product(r.out_shape, 0, last);
    const std::int64_t row_blocks = r.out_shape[last];
    const std::int64_t inner = r.inner;
    if (rows == 0 || row_blocks == 0 || inner == 0) {
        return;
    }
    // offsets[d][c]: where output coordinate c of dimension d starts in x, in elements.
    std::vector<std::vector<std::int64_t>> offsets(static_cast<std::size_t>(last));
    std::int64_t stride = r.in_shape[last] * inner;
    for (int d = last - 1; d >= 0; --d) {
        auto& o = offsets[static_cast<std::size_t>(d)];
        o.resize(static_cast<std::size_t>(r.out_shape[d]));
        for (std::int64_t c = 0; c < r.out_shape[d]; ++c) {
            o[static_cast<std::size_t>(c)] = r.maps[d][c] * stride;
        }
        stride *= r.in_shape[d];
    }
    const std::vector<Run> runs = runs_of(r.maps[last], row_blocks);
    const std::int64_t row_length = row_blocks * inner;
    // Each output row is cut into pieces of at most `piece` elements, so that a copy with few
    // long rows (a flip along the first dimension leaves one row of whole blocks) still spreads
    // over the threads. A task is one piece of one row.
    constexpr std::int64_t piece = 1 << 14; // 64 KB of floats
    const std::int64_t pieces = (row_length + piece - 1) / piece;

    // Copies elements [lo, hi) of the output row from the source row, run by run.
    auto copy_piece = [&](const float* src_row, float* dst_row, std::int64_t lo, std::int64_t hi) {
        // The first run that ends after lo (runs are sorted by their output position).
        auto run =
            std::upper_bound(runs.begin(), runs.end(), lo, [inner](std::int64_t e, const Run& u) {
                return e < (u.dst + u.length) * inner;
            });
        for (; run != runs.end() && run->dst * inner < hi; ++run) {
            const std::int64_t run_begin = run->dst * inner;
            const std::int64_t from = std::max(lo, run_begin);
            const std::int64_t to = std::min(hi, (run->dst + run->length) * inner);
            if (run->step == 1) { // contiguous on both sides
                copy_blocks(src_row + run->src * inner + (from - run_begin), dst_row + from,
                            to - from);
                continue;
            }
            if (inner == 1) { // single elements, reversed (step -1) or repeated (step 0)
                const float* src = src_row + run->src - run_begin * run->step;
                for (std::int64_t e = from; e < to; ++e) {
                    dst_row[e] = src[e * run->step];
                }
                continue;
            }
            // Block by block; the first and last block of the piece may be partial.
            for (std::int64_t e = from; e < to;) {
                const std::int64_t k = (e - run_begin) / inner;
                const std::int64_t block_end = std::min(to, run_begin + (k + 1) * inner);
                const float* block = src_row + (run->src + k * run->step) * inner;
                copy_blocks(block + (e - run_begin - k * inner), dst_row + e, block_end - e);
                e = block_end;
            }
        }
    };

    for_range(parallel, rows * pieces, std::min(piece, row_length),
              [&](std::int64_t begin, std::int64_t end) {
                  // The source row of the current output row, kept up to date with an odometer
                  // (consecutive tasks are usually in the same or the next row).
                  std::vector<std::int64_t> coordinate(static_cast<std::size_t>(last));
                  std::int64_t source = 0;
                  std::int64_t current = begin / pieces;
                  for (std::int64_t rest = current, d = last - 1; d >= 0; --d) {
                      const auto du = static_cast<std::size_t>(d);
                      coordinate[du] = rest % r.out_shape[d];
                      rest /= r.out_shape[d];
                      source += offsets[du][static_cast<std::size_t>(coordinate[du])];
                  }
                  for (std::int64_t task = begin; task < end; ++task) {
                      const std::int64_t row = task / pieces;
                      for (; current < row; ++current) {
                          for (int d = last - 1; d >= 0; --d) {
                              const auto du = static_cast<std::size_t>(d);
                              const auto& o = offsets[du];
                              source -= o[static_cast<std::size_t>(coordinate[du])];
                              if (++coordinate[du] < r.out_shape[d]) {
                                  source += o[static_cast<std::size_t>(coordinate[du])];
                                  break;
                              }
                              coordinate[du] = 0;
                              source += o[0];
                          }
                      }
                      const std::int64_t lo = task % pieces * piece;
                      copy_piece(x + source, out + row * row_length, lo,
                                 std::min(row_length, lo + piece));
                  }
              });
}

// ---- triangles -------------------------------------------------------------------------------

void triangle(bool parallel, const float* x, float* out, std::int64_t batch, std::int64_t rows,
              std::int64_t cols, std::int64_t diagonal, bool upper) {
    for_range(parallel, batch * rows, cols, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t r = begin; r < end; ++r) {
            const std::int64_t i = r % rows;
            // Kept columns are [keep_begin, keep_end); the rest of the row is zero.
            const std::int64_t edge =
                std::clamp(i + diagonal + (upper ? 0 : 1), std::int64_t{0}, cols);
            const std::int64_t keep_begin = upper ? edge : 0;
            const std::int64_t keep_end = upper ? cols : edge;
            const float* src = x + r * cols;
            float* dst = out + r * cols;
            std::fill(dst, dst + keep_begin, 0.0f);
            copy_blocks(src + keep_begin, dst + keep_begin, keep_end - keep_begin);
            std::fill(dst + keep_end, dst + cols, 0.0f);
        }
    });
}

// ---- strided view writes -----------------------------------------------------------------------

void scatter_view(bool parallel, const float* x, const float* src, float* out, std::int64_t n,
                  std::int64_t offset, const std::int64_t* shape, const std::int64_t* strides,
                  int ndim) {
    for_range(parallel, n, 1, [&](std::int64_t begin, std::int64_t end) {
        if (x != nullptr) {
            copy_blocks(x + begin, out + begin, end - begin);
        } else {
            std::fill(out + begin, out + end, 0.0f);
        }
    });
    const std::int64_t count = product(shape, 0, ndim);
    if (count == 0) {
        return;
    }
    // Rows of the last dimension: one memcpy when its stride is 1, element by element otherwise.
    const bool unit_rows = ndim > 0 && strides[ndim - 1] == 1;
    const int walked = unit_rows ? ndim - 1 : ndim;
    const std::int64_t row = unit_rows ? shape[ndim - 1] : 1;
    float* base = out + offset;
    for_range(parallel, count / row, row, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t linear = begin; linear < end; ++linear) {
            std::int64_t target = 0;
            for (std::int64_t rest = linear, d = walked - 1; d >= 0; --d) {
                target += rest % shape[d] * strides[d];
                rest /= shape[d];
            }
            if (unit_rows) {
                copy_blocks(src + linear * row, base + target, row);
            } else {
                base[target] = src[linear];
            }
        }
    });
}

// ---- sum_to_shape ----------------------------------------------------------------------------

// Output columns one task accumulates (2 KB of double partial sums).
constexpr std::int64_t column_chunk = 256;

// The summed and kept dimensions after merging neighbours of the same kind (size-1 dimensions
// dropped), each with its stride in x. The output is the kept dimensions in order.
struct Axes {
    std::vector<std::int64_t> size, stride;

    std::int64_t count() const {
        std::int64_t c = 1;
        for (const std::int64_t s : size) {
            c *= s;
        }
        return c;
    }
};

// Element offset of item `index` of `axes` in row-major order.
std::int64_t offset_of(const Axes& axes, std::int64_t index) {
    std::int64_t offset = 0;
    for (std::size_t d = axes.size.size(); d-- > 0;) {
        offset += index % axes.size[d] * axes.stride[d];
        index /= axes.size[d];
    }
    return offset;
}

// Advances `coordinate` (row-major over `axes`) by one and returns the change of the offset.
std::int64_t step_offset(const Axes& axes, std::vector<std::int64_t>& coordinate) {
    std::int64_t change = 0;
    for (std::size_t d = axes.size.size(); d-- > 0;) {
        if (++coordinate[d] < axes.size[d]) {
            return change + axes.stride[d];
        }
        change -= (axes.size[d] - 1) * axes.stride[d];
        coordinate[d] = 0;
    }
    return change;
}

void sum_to_shape(bool parallel, const float* x, float* out, const std::int64_t* shape,
                  const std::int64_t* target, int ndim) {
    // Merge dimensions: kind 1 = summed (target 1, shape > 1), kind 0 = kept (shape > 1).
    std::vector<std::int64_t> sizes;
    std::vector<int> kinds;
    for (int d = 0; d < ndim; ++d) {
        if (shape[d] == 1) {
            continue;
        }
        const int kind = target[d] == 1 ? 1 : 0;
        if (!kinds.empty() && kinds.back() == kind) {
            sizes.back() *= shape[d];
        } else {
            sizes.push_back(shape[d]);
            kinds.push_back(kind);
        }
    }
    Axes kept, summed;
    std::int64_t stride = 1;
    for (std::size_t d = sizes.size(); d-- > 0;) {
        Axes& axes = kinds[d] == 1 ? summed : kept;
        axes.size.insert(axes.size.begin(), sizes[d]);
        axes.stride.insert(axes.stride.begin(), stride);
        stride *= sizes[d];
    }
    // The innermost dimension decides the access pattern. Kept innermost: each summed item adds
    // a contiguous vector of `width` outputs. Summed innermost: each output is a sum of contiguous
    // runs of `run` elements.
    const bool kept_inner = !kinds.empty() && kinds.back() == 0;
    const std::int64_t width = kept_inner ? kept.size.back() : 1;
    const std::int64_t run = !kept_inner && !kinds.empty() ? summed.size.back() : 1;
    if (kept_inner) {
        kept.size.pop_back();
        kept.stride.pop_back();
    }
    const std::int64_t outer = kept.count();          // output vectors
    const std::int64_t items = summed.count();        // summed items per output vector
    const std::int64_t total = outer * width * items; // elements of x
    if (total == 0) {
        std::fill(out, out + outer * width, 0.0f);
        return;
    }

    // Work is cut into (output vector, column chunk, summed chunk) tasks. When there are few
    // output columns, the summed items are split into `chunks` fixed pieces whose double partial
    // sums are added in chunk order afterwards; the split depends only on the shape.
    const std::int64_t column_chunks = (width + column_chunk - 1) / column_chunk;
    const std::int64_t output_tasks = outer * column_chunks;
    std::int64_t chunks = 1;
    if (output_tasks < 64) {
        chunks = std::clamp<std::int64_t>(total / (1 << 18), 1, 16);
        chunks = std::min(chunks, items);
    }
    const std::int64_t chunk_items = (items + chunks - 1) / chunks;
    chunks = (items + chunk_items - 1) / chunk_items;
    std::vector<double> partial(chunks > 1 ? static_cast<std::size_t>(chunks * outer * width) : 0);

    const std::int64_t task_cost = (total + output_tasks * chunks - 1) / (output_tasks * chunks);
    for_range(parallel, output_tasks * chunks, task_cost,
              [&](std::int64_t begin, std::int64_t end) {
                  double acc[column_chunk];
                  std::vector<std::int64_t> coordinate(summed.size.size());
                  for (std::int64_t task = begin; task < end; ++task) {
                      const std::int64_t chunk = task % chunks;
                      const std::int64_t o = task / chunks / column_chunks;
                      const std::int64_t col0 = task / chunks % column_chunks * column_chunk;
                      const std::int64_t cols = std::min(column_chunk, width - col0);
                      const std::int64_t first = chunk * chunk_items;
                      const std::int64_t last = std::min(items, first + chunk_items);
                      const float* base = x + offset_of(kept, o) + col0;
                      std::fill(acc, acc + cols, 0.0);
                      if (kept_inner) {
                          // Summed coordinates of item `first`, then step through the items.
                          std::int64_t position = offset_of(summed, first);
                          for (std::int64_t rest = first,
                                            d = static_cast<std::int64_t>(coordinate.size()) - 1;
                               d >= 0; --d) {
                              const auto du = static_cast<std::size_t>(d);
                              coordinate[du] = rest % summed.size[du];
                              rest /= summed.size[du];
                          }
                          for (std::int64_t item = first; item < last; ++item) {
                              const float* v = base + position;
                              for (std::int64_t k = 0; k < cols; ++k) {
                                  acc[k] += v[k];
                              }
                              position += step_offset(summed, coordinate);
                          }
                      } else {
                          // Items run along contiguous stretches of `run` elements (the innermost summed
                          // dimension); a chunk may start and end inside one.
                          double sum = 0.0;
                          for (std::int64_t item = first; item < last;) {
                              const std::int64_t in_run = item % run;
                              const std::int64_t length = std::min(run - in_run, last - item);
                              const float* v = base + offset_of(summed, item);
                              for (std::int64_t k = 0; k < length; ++k) {
                                  sum += v[k];
                              }
                              item += length;
                          }
                          acc[0] = sum;
                      }
                      if (chunks == 1) {
                          for (std::int64_t k = 0; k < cols; ++k) {
                              out[o * width + col0 + k] = static_cast<float>(acc[k]);
                          }
                      } else {
                          double* p = partial.data() + (chunk * outer + o) * width + col0;
                          std::copy(acc, acc + cols, p);
                      }
                  }
              });
    if (chunks > 1) {
        const std::int64_t outputs = outer * width;
        for_range(parallel, outputs, chunks, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                double sum = 0.0;
                for (std::int64_t c = 0; c < chunks; ++c) {
                    sum += partial[static_cast<std::size_t>(c * outputs + i)];
                }
                out[i] = static_cast<float>(sum);
            }
        });
    }
}

template <typename T, typename Value>
void arange(bool parallel, T* out, std::int64_t n, Value start, Value step) {
    for_range(parallel, n, 1, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            out[i] = static_cast<T>(start + static_cast<Value>(i) * step);
        }
    });
}

} // namespace

void remap_f32_sequential(const float* x, float* out, const Remap& remap_plan) {
    remap(false, x, out, remap_plan);
}

void remap_f32_parallel(const float* x, float* out, const Remap& remap_plan) {
    remap(true, x, out, remap_plan);
}

void triangle_f32_sequential(const float* x, float* out, std::int64_t batch, std::int64_t rows,
                             std::int64_t cols, std::int64_t diagonal, bool upper) {
    triangle(false, x, out, batch, rows, cols, diagonal, upper);
}

void triangle_f32_parallel(const float* x, float* out, std::int64_t batch, std::int64_t rows,
                           std::int64_t cols, std::int64_t diagonal, bool upper) {
    triangle(true, x, out, batch, rows, cols, diagonal, upper);
}

void scatter_view_f32_sequential(const float* x, const float* src, float* out, std::int64_t n,
                                 std::int64_t offset, const std::int64_t* shape,
                                 const std::int64_t* strides, int ndim) {
    scatter_view(false, x, src, out, n, offset, shape, strides, ndim);
}

void scatter_view_f32_parallel(const float* x, const float* src, float* out, std::int64_t n,
                               std::int64_t offset, const std::int64_t* shape,
                               const std::int64_t* strides, int ndim) {
    scatter_view(true, x, src, out, n, offset, shape, strides, ndim);
}

void sum_to_shape_f32_sequential(const float* x, float* out, const std::int64_t* shape,
                                 const std::int64_t* target, int ndim) {
    sum_to_shape(false, x, out, shape, target, ndim);
}

void sum_to_shape_f32_parallel(const float* x, float* out, const std::int64_t* shape,
                               const std::int64_t* target, int ndim) {
    sum_to_shape(true, x, out, shape, target, ndim);
}

void arange_f32_sequential(float* out, std::int64_t n, double start, double step) {
    arange(false, out, n, start, step);
}

void arange_f32_parallel(float* out, std::int64_t n, double start, double step) {
    arange(true, out, n, start, step);
}

void arange_i64_sequential(std::int64_t* out, std::int64_t n, std::int64_t start,
                           std::int64_t step) {
    arange(false, out, n, start, step);
}

void arange_i64_parallel(std::int64_t* out, std::int64_t n, std::int64_t start, std::int64_t step) {
    arange(true, out, n, start, step);
}

} // namespace mensurflow::cpu
