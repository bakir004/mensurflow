// CPU shape kernels: remapping copies, triangles, writes into strided views, sum_to_shape, arange.
#include "backends/cpu/ops/movement/shape.hpp"

#include "backends/cpu/parallel.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#endif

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
    // Rows of the last dimension: one memcpy when its stride is 1, a strided loop otherwise (a
    // slice with a step). The offset of each row comes from an odometer over the other dimensions,
    // set up once per task, so no element pays a division.
    const int walked = ndim > 0 ? ndim - 1 : 0;
    const std::int64_t row = ndim > 0 ? shape[ndim - 1] : 1;
    const std::int64_t step = ndim > 0 ? strides[ndim - 1] : 1;
    float* base = out + offset;
    for_range(parallel, count / row, row, [&](std::int64_t begin, std::int64_t end) {
        std::vector<std::int64_t> coordinate(static_cast<std::size_t>(walked));
        std::int64_t target = 0;
        for (std::int64_t rest = begin, d = walked - 1; d >= 0; --d) {
            const auto du = static_cast<std::size_t>(d);
            coordinate[du] = rest % shape[d];
            rest /= shape[d];
            target += coordinate[du] * strides[d];
        }
        for (std::int64_t r = begin; r < end; ++r) {
            const float* from = src + r * row;
            float* to = base + target;
            if (step == 1) {
                copy_blocks(from, to, row);
            } else {
                for (std::int64_t k = 0; k < row; ++k) {
                    to[k * step] = from[k];
                }
            }
            for (int d = walked - 1; d >= 0; --d) {
                const auto du = static_cast<std::size_t>(d);
                if (++coordinate[du] < shape[d]) {
                    target += strides[d];
                    break;
                }
                target -= (shape[d] - 1) * strides[d];
                coordinate[du] = 0;
            }
        }
    });
}

// ---- sum_to_shape ----------------------------------------------------------------------------

// Output columns one task accumulates (2 KB of double partial sums).
constexpr std::int64_t column_chunk = 256;

// The sum of a contiguous run in double. One double accumulator is a chain of dependent adds (about
// 4 cycles per element); eight independent lanes (lane k adds the elements i % 8 == k, combined in
// lane order, then the tail) let the adds overlap. With SSE2 (every x86-64 CPU) the lanes are four
// __m128d registers fed by float-to-double conversions; elsewhere the same lanes are a plain loop.
// Both give the same bits.
constexpr int lanes = 8;

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
double run_sum(const float* v, std::int64_t n) {
    __m128d a0 = _mm_setzero_pd(), a1 = _mm_setzero_pd(), a2 = _mm_setzero_pd(),
            a3 = _mm_setzero_pd();
    std::int64_t i = 0;
    for (; i + lanes <= n; i += lanes) {
        const __m128 lo = _mm_loadu_ps(v + i);
        const __m128 hi = _mm_loadu_ps(v + i + 4);
        a0 = _mm_add_pd(a0, _mm_cvtps_pd(lo));
        a1 = _mm_add_pd(a1, _mm_cvtps_pd(_mm_movehl_ps(lo, lo)));
        a2 = _mm_add_pd(a2, _mm_cvtps_pd(hi));
        a3 = _mm_add_pd(a3, _mm_cvtps_pd(_mm_movehl_ps(hi, hi)));
    }
    double acc[lanes];
    _mm_storeu_pd(acc, a0);
    _mm_storeu_pd(acc + 2, a1);
    _mm_storeu_pd(acc + 4, a2);
    _mm_storeu_pd(acc + 6, a3);
    double total = 0.0;
    for (const double lane : acc) {
        total += lane;
    }
    for (; i < n; ++i) {
        total += static_cast<double>(v[i]);
    }
    return total;
}
#else
double run_sum(const float* v, std::int64_t n) {
    double acc[lanes] = {};
    std::int64_t i = 0;
    for (; i + lanes <= n; i += lanes) {
        for (int k = 0; k < lanes; ++k) {
            acc[k] += static_cast<double>(v[i + k]);
        }
    }
    double total = 0.0;
    for (const double lane : acc) {
        total += lane;
    }
    for (; i < n; ++i) {
        total += static_cast<double>(v[i]);
    }
    return total;
}
#endif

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
                              sum += run_sum(base + offset_of(summed, item), length);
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

// ---- depth_to_space / space_to_depth -----------------------------------------------------------

// The input channel of depth_to_space (output channel of space_to_depth) holding block position
// (p, q) of channel k.
inline std::int64_t depth_channel(std::int64_t k, std::int64_t p, std::int64_t q, std::int64_t c,
                                  std::int64_t b, bool crd) {
    return crd ? (k * b + p) * b + q : (p * b + q) * c + k;
}

void depth_to_space(bool parallel, const float* x, float* out, std::int64_t n, std::int64_t c,
                    std::int64_t h, std::int64_t w, std::int64_t b, bool crd) {
    const std::int64_t out_h = h * b;
    const std::int64_t out_w = w * b;
    // Output row (s, k, i * b + p) interleaves row i of the b input channels (k, p, 0 .. b - 1).
    for_range(parallel, n * c * out_h, out_w, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t r = begin; r < end; ++r) {
            const std::int64_t oh = r % out_h;
            const std::int64_t k = r / out_h % c;
            const std::int64_t sample = r / (out_h * c);
            const std::int64_t i = oh / b;
            const std::int64_t p = oh % b;
            float* dst = out + r * out_w;
            for (std::int64_t q = 0; q < b; ++q) {
                const float* src =
                    x + ((sample * c * b * b + depth_channel(k, p, q, c, b, crd)) * h + i) * w;
                for (std::int64_t j = 0; j < w; ++j) {
                    dst[j * b + q] = src[j];
                }
            }
        }
    });
}

void space_to_depth(bool parallel, const float* x, float* out, std::int64_t n, std::int64_t c,
                    std::int64_t h, std::int64_t w, std::int64_t b, bool crd) {
    const std::int64_t channels = c * b * b;
    // Output row (s, channel(k, p, q), i) is every b-th element of input row (s, k, i * b + p),
    // starting at q.
    for_range(parallel, n * channels * h, w, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t r = begin; r < end; ++r) {
            const std::int64_t i = r % h;
            const std::int64_t oc = r / h % channels;
            const std::int64_t sample = r / (h * channels);
            const std::int64_t k = crd ? oc / (b * b) : oc % c;
            const std::int64_t p = crd ? oc / b % b : oc / c / b;
            const std::int64_t q = crd ? oc % b : oc / c % b;
            const float* src = x + ((sample * c + k) * h * b + i * b + p) * w * b + q;
            float* dst = out + r * w;
            for (std::int64_t j = 0; j < w; ++j) {
                dst[j] = src[j * b];
            }
        }
    });
}

// ---- space_to_batch / batch_to_space -----------------------------------------------------------

// `inner` contiguous elements from src, or zeros when src is null.
inline void copy_inner(const float* src, float* dst, std::int64_t inner) {
    if (src == nullptr) {
        std::fill(dst, dst + inner, 0.0f);
    } else if (inner == 1) {
        *dst = *src;
    } else {
        copy_blocks(src, dst, inner);
    }
}

void space_to_batch(bool parallel, const float* x, float* out, const SpaceBatch& g) {
    const int m = g.m;
    const int last = m - 1;
    const std::int64_t blocks = product(g.block, 0, m);
    // Strides of the unblocked spatial dimensions in x, in elements.
    std::vector<std::int64_t> stride(static_cast<std::size_t>(m));
    stride[static_cast<std::size_t>(last)] = g.inner;
    for (int d = last - 1; d >= 0; --d) {
        stride[static_cast<std::size_t>(d)] =
            stride[static_cast<std::size_t>(d) + 1] * g.space[d + 1];
    }
    const std::int64_t plane = stride[0] * g.space[0]; // one (sample, middle) entry of x
    const std::int64_t row_length = g.blocked[last] * g.inner;
    // Output row: (block offset, sample, middle, blocked[0 .. m-2]); it runs along the last blocked
    // dimension, reading every block[last]-th element block of one input row (or padding).
    const std::int64_t rows = blocks * g.batch * g.middle * product(g.blocked, 0, last);
    for_range(parallel, rows, row_length, [&](std::int64_t begin, std::int64_t end) {
        std::vector<std::int64_t> t(static_cast<std::size_t>(m)), o(static_cast<std::size_t>(m));
        for (std::int64_t r = begin; r < end; ++r) {
            std::int64_t rest = r;
            for (int d = last - 1; d >= 0; --d) {
                t[static_cast<std::size_t>(d)] = rest % g.blocked[d];
                rest /= g.blocked[d];
            }
            const std::int64_t mid = rest % g.middle;
            rest /= g.middle;
            const std::int64_t sample = rest % g.batch;
            rest /= g.batch;
            for (int d = last; d >= 0; --d) {
                o[static_cast<std::size_t>(d)] = rest % g.block[d];
                rest /= g.block[d];
            }
            float* dst = out + r * row_length;
            std::int64_t source = (sample * g.middle + mid) * plane;
            bool inside = true;
            for (int d = 0; d < last && inside; ++d) {
                const auto du = static_cast<std::size_t>(d);
                const std::int64_t i = t[du] * g.block[d] + o[du] - g.before[d];
                inside = i >= 0 && i < g.space[d];
                source += i * stride[du];
            }
            if (!inside) {
                std::fill(dst, dst + row_length, 0.0f);
                continue;
            }
            // Blocked position tl reads unblocked position tl * b + shift; [lo, hi) are the tl
            // inside the input, the rest is padding.
            const std::int64_t b = g.block[last];
            const std::int64_t shift = o[static_cast<std::size_t>(last)] - g.before[last];
            const std::int64_t lo = shift >= 0 ? 0 : (-shift + b - 1) / b;
            const std::int64_t reach = g.space[last] - 1 - shift;
            const std::int64_t hi = reach < 0 ? 0 : std::min(g.blocked[last], reach / b + 1);
            std::fill(dst, dst + std::min(lo, g.blocked[last]) * g.inner, 0.0f);
            if (hi < g.blocked[last]) {
                std::fill(dst + std::max(hi, std::int64_t{0}) * g.inner, dst + row_length, 0.0f);
            }
            const float* from = x + source + shift * g.inner;
            if (g.inner == 1) {
                for (std::int64_t tl = lo; tl < hi; ++tl) {
                    dst[tl] = from[tl * b];
                }
            } else {
                for (std::int64_t tl = lo; tl < hi; ++tl) {
                    copy_blocks(from + tl * b * g.inner, dst + tl * g.inner, g.inner);
                }
            }
        }
    });
}

void batch_to_space(bool parallel, const float* x, float* out, const SpaceBatch& g) {
    const int m = g.m;
    const int last = m - 1;
    // Strides of the blocked spatial dimensions in x, in elements.
    std::vector<std::int64_t> stride(static_cast<std::size_t>(m));
    stride[static_cast<std::size_t>(last)] = g.inner;
    for (int d = last - 1; d >= 0; --d) {
        stride[static_cast<std::size_t>(d)] =
            stride[static_cast<std::size_t>(d) + 1] * g.blocked[d + 1];
    }
    const std::int64_t plane = stride[0] * g.blocked[0];
    const std::int64_t row_length = g.space[last] * g.inner;
    // Output row: (sample, middle, space[0 .. m-2]); along the last dimension the block offset
    // changes from element to element, so each element block picks its batch entry.
    const std::int64_t rows = g.batch * g.middle * product(g.space, 0, last);
    for_range(parallel, rows, row_length, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t r = begin; r < end; ++r) {
            std::int64_t rest = r;
            std::int64_t lead = 0;       // offset of the leading blocked positions in a plane
            std::int64_t lead_block = 0; // row-major index of their block offsets
            std::int64_t scale = 1;
            for (int d = last - 1; d >= 0; --d) {
                const std::int64_t q = rest % g.space[d] + g.before[d];
                rest /= g.space[d];
                lead += q / g.block[d] * stride[static_cast<std::size_t>(d)];
                lead_block += q % g.block[d] * scale;
                scale *= g.block[d];
            }
            const std::int64_t mid = rest % g.middle;
            const std::int64_t sample = rest / g.middle;
            float* dst = out + r * row_length;
            // Along the last dimension the block offset cycles; for each offset om the output
            // positions s with (s + before) % b == om read consecutive positions of one batch
            // entry, so each offset is one strided loop.
            const std::int64_t b = g.block[last];
            for (std::int64_t om = 0; om < b; ++om) {
                const std::int64_t s0 = ((om - g.before[last]) % b + b) % b;
                const std::int64_t entry = (lead_block * b + om) * g.batch + sample;
                const float* src = x + (entry * g.middle + mid) * plane + lead +
                                   (s0 + g.before[last]) / b * g.inner;
                if (g.inner == 1) {
                    for (std::int64_t s = s0, t = 0; s < g.space[last]; s += b, ++t) {
                        dst[s] = src[t];
                    }
                } else {
                    for (std::int64_t s = s0, t = 0; s < g.space[last]; s += b, ++t) {
                        copy_blocks(src + t * g.inner, dst + s * g.inner, g.inner);
                    }
                }
            }
        }
    });
}

// ---- reverse_sequence --------------------------------------------------------------------------

void reverse_sequence(bool parallel, const float* x, const std::int64_t* lengths, float* out,
                      std::int64_t outer, std::int64_t a, std::int64_t middle, std::int64_t b,
                      std::int64_t inner, bool seq_first) {
    // A task is one (outer, a, middle) group: b blocks of `inner` elements.
    for_range(parallel, outer * a * middle, b * inner, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t group = begin; group < end; ++group) {
            const std::int64_t mid = group % middle;
            const std::int64_t i = group / middle % a;
            const std::int64_t o = group / (middle * a);
            for (std::int64_t j = 0; j < b; ++j) {
                const std::int64_t t = seq_first ? i : j;
                const std::int64_t length = lengths[seq_first ? j : i];
                const std::int64_t from = t < length ? length - 1 - t : t;
                const std::int64_t si = seq_first ? from : i;
                const std::int64_t sj = seq_first ? j : from;
                copy_inner(x + (((o * a + si) * middle + mid) * b + sj) * inner,
                           out + (group * b + j) * inner, inner);
            }
        }
    });
}

void copy_bytes(bool parallel, const void* x, void* out, std::int64_t bytes) {
    const auto* from = static_cast<const unsigned char*>(x);
    auto* to = static_cast<unsigned char*>(out);
    // Pieces of 4 KB (1024 floats' worth), so the grain is counted in elements like elsewhere.
    constexpr std::int64_t piece = 4096;
    for_range(parallel, (bytes + piece - 1) / piece, piece / 4,
              [&](std::int64_t begin, std::int64_t end) {
                  const std::int64_t lo = begin * piece;
                  const std::int64_t hi = std::min(bytes, end * piece);
                  std::memcpy(to + lo, from + lo, static_cast<std::size_t>(hi - lo));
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

void depth_to_space_f32_sequential(const float* x, float* out, std::int64_t n, std::int64_t c,
                                   std::int64_t h, std::int64_t w, std::int64_t b, bool crd) {
    depth_to_space(false, x, out, n, c, h, w, b, crd);
}

void depth_to_space_f32_parallel(const float* x, float* out, std::int64_t n, std::int64_t c,
                                 std::int64_t h, std::int64_t w, std::int64_t b, bool crd) {
    depth_to_space(true, x, out, n, c, h, w, b, crd);
}

void space_to_depth_f32_sequential(const float* x, float* out, std::int64_t n, std::int64_t c,
                                   std::int64_t h, std::int64_t w, std::int64_t b, bool crd) {
    space_to_depth(false, x, out, n, c, h, w, b, crd);
}

void space_to_depth_f32_parallel(const float* x, float* out, std::int64_t n, std::int64_t c,
                                 std::int64_t h, std::int64_t w, std::int64_t b, bool crd) {
    space_to_depth(true, x, out, n, c, h, w, b, crd);
}

void space_to_batch_f32_sequential(const float* x, float* out, const SpaceBatch& g) {
    space_to_batch(false, x, out, g);
}

void space_to_batch_f32_parallel(const float* x, float* out, const SpaceBatch& g) {
    space_to_batch(true, x, out, g);
}

void batch_to_space_f32_sequential(const float* x, float* out, const SpaceBatch& g) {
    batch_to_space(false, x, out, g);
}

void batch_to_space_f32_parallel(const float* x, float* out, const SpaceBatch& g) {
    batch_to_space(true, x, out, g);
}

void reverse_sequence_f32_sequential(const float* x, const std::int64_t* lengths, float* out,
                                     std::int64_t outer, std::int64_t a, std::int64_t middle,
                                     std::int64_t b, std::int64_t inner, bool seq_first) {
    reverse_sequence(false, x, lengths, out, outer, a, middle, b, inner, seq_first);
}

void reverse_sequence_f32_parallel(const float* x, const std::int64_t* lengths, float* out,
                                   std::int64_t outer, std::int64_t a, std::int64_t middle,
                                   std::int64_t b, std::int64_t inner, bool seq_first) {
    reverse_sequence(true, x, lengths, out, outer, a, middle, b, inner, seq_first);
}

void copy_bytes_sequential(const void* x, void* out, std::int64_t bytes) {
    copy_bytes(false, x, out, bytes);
}

void copy_bytes_parallel(const void* x, void* out, std::int64_t bytes) {
    copy_bytes(true, x, out, bytes);
}

} // namespace mensurflow::cpu
