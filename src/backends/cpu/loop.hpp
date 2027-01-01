// The loops the CPU kernels outside BLAS are built from: maps over broadcast, strided tensors and
// reductions along axes. A kernel supplies only its inner loop or its reducer; this file walks the views
// (no copies) and splits the work over OpenMP threads.
#pragma once

#include "backends/cpu/backend.hpp"
#include "tensor/layout.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <type_traits>
#include <vector>

namespace mensurflow {

// Calls f with a value of the dtype's element type (uint8_t for boolean), so a kernel templated on the
// element type runs for every dtype: with_dtype(t.dtype, [&](auto zero) { using T = decltype(zero); ... }).
template <class F>
decltype(auto) with_dtype(DType dtype, F&& f) {
    switch (dtype) {
    case DType::i32:
        return f(int32_t{});
    case DType::i64:
        return f(int64_t{});
    case DType::boolean:
        return f(uint8_t{});
    case DType::f32:
        break;
    }
    return f(float{});
}

template <class T>
constexpr DType dtype_of() {
    if constexpr (std::is_same_v<T, float>) {
        return DType::f32;
    } else if constexpr (std::is_same_v<T, int32_t>) {
        return DType::i32;
    } else if constexpr (std::is_same_v<T, int64_t>) {
        return DType::i64;
    } else {
        static_assert(std::is_same_v<T, uint8_t>);
        return DType::boolean;
    }
}

// ---- maps ----

// Calls segment(n, offsets, steps) on runs of the loop: n elements, element j of operand k at
// offsets[k] + j * steps[k]. The runs together visit every element once; with threads > 1 they run in
// parallel, so segment must only write its own elements.
template <class Segment>
void for_segments(const MapLoop& loop, int threads, Segment&& segment) {
    const int dims = int(loop.shape.size());
    const int operands = loop.operands;
    int64_t count = 1;
    for (int64_t size : loop.shape) {
        count *= size;
    }
    if (count == 0) {
        return;
    }
    if (dims == 0) {
        const std::array<int64_t, max_operands> steps = {};
        segment(int64_t(1), loop.offsets.data(), steps.data());
        return;
    }
    const int64_t inner = loop.shape[size_t(dims - 1)];
    std::array<int64_t, max_operands> steps = {};
    for (int k = 0; k < operands; ++k) {
        steps[size_t(k)] = loop.strides[size_t(k)][size_t(dims - 1)];
    }
    // A few blocks per thread, so uneven blocks even out; one block when single-threaded.
    const int64_t blocks = threads <= 1 ? 1 : std::min<int64_t>(count / 2048 + 1, int64_t(threads) * 4);
    const int64_t per_block = (count + blocks - 1) / blocks;
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
    for (int64_t b = 0; b < blocks; ++b) {
        const int64_t start = b * per_block, end = std::min(count, start + per_block);
        if (start >= end) {
            continue;
        }
        std::vector<int64_t> index(static_cast<size_t>(dims));
        std::array<int64_t, max_operands> at = loop.offsets;
        int64_t rest = start;
        for (int d = dims - 1; d >= 0; --d) {
            index[size_t(d)] = rest % loop.shape[size_t(d)];
            rest /= loop.shape[size_t(d)];
            for (int k = 0; k < operands; ++k) {
                at[size_t(k)] += index[size_t(d)] * loop.strides[size_t(k)][size_t(d)];
            }
        }
        for (int64_t i = start; i < end;) {
            const int64_t n = std::min(end - i, inner - index[size_t(dims - 1)]);
            segment(n, at.data(), steps.data());
            i += n;
            index[size_t(dims - 1)] += n;
            for (int k = 0; k < operands; ++k) {
                at[size_t(k)] += n * steps[size_t(k)];
            }
            // Carry into the outer dimensions, like an odometer.
            for (int d = dims - 1; d > 0 && index[size_t(d)] == loop.shape[size_t(d)]; --d) {
                index[size_t(d)] = 0;
                ++index[size_t(d - 1)];
                for (int k = 0; k < operands; ++k) {
                    at[size_t(k)] += loop.strides[size_t(k)][size_t(d - 1)] -
                                     loop.shape[size_t(d)] * loop.strides[size_t(k)][size_t(d)];
                }
            }
        }
    }
}

// out[i] = f(x[i]) over a map loop of (out, x). The SIMD version asks the compiler to vectorize the inner
// loop; the scalar one forbids it.
template <bool Simd, class Out, class X, class F>
void map_run(const MapLoop& loop, int threads, Out* out, const X* x, F f) {
    for_segments(loop, threads, [&](int64_t n, const int64_t* at, const int64_t* step) {
        Out* o = out + at[0];
        const X* a = x + at[1];
        const int64_t so = step[0], sa = step[1];
        if constexpr (Simd) {
MF_OMP_SIMD()
            for (int64_t j = 0; j < n; ++j) {
                o[j * so] = f(a[j * sa]);
            }
        } else {
            MF_NO_VECTORIZE
            for (int64_t j = 0; j < n; ++j) {
                o[j * so] = f(a[j * sa]);
            }
        }
    });
}

// out[i] = f(x[i], y[i]) over a map loop of (out, x, y).
template <bool Simd, class Out, class X, class Y, class F>
void map_run(const MapLoop& loop, int threads, Out* out, const X* x, const Y* y, F f) {
    for_segments(loop, threads, [&](int64_t n, const int64_t* at, const int64_t* step) {
        Out* o = out + at[0];
        const X* a = x + at[1];
        const Y* b = y + at[2];
        const int64_t so = step[0], sa = step[1], sb = step[2];
        if constexpr (Simd) {
MF_OMP_SIMD()
            for (int64_t j = 0; j < n; ++j) {
                o[j * so] = f(a[j * sa], b[j * sb]);
            }
        } else {
            MF_NO_VECTORIZE
            for (int64_t j = 0; j < n; ++j) {
                o[j * so] = f(a[j * sa], b[j * sb]);
            }
        }
    });
}

// out[i] = f(x[i], y[i], z[i]) over a map loop of (out, x, y, z).
template <bool Simd, class Out, class X, class Y, class Z, class F>
void map_run(const MapLoop& loop, int threads, Out* out, const X* x, const Y* y, const Z* z, F f) {
    for_segments(loop, threads, [&](int64_t n, const int64_t* at, const int64_t* step) {
        Out* o = out + at[0];
        const X* a = x + at[1];
        const Y* b = y + at[2];
        const Z* c = z + at[3];
        const int64_t so = step[0], sa = step[1], sb = step[2], sc = step[3];
        if constexpr (Simd) {
MF_OMP_SIMD()
            for (int64_t j = 0; j < n; ++j) {
                o[j * so] = f(a[j * sa], b[j * sb], c[j * sc]);
            }
        } else {
            MF_NO_VECTORIZE
            for (int64_t j = 0; j < n; ++j) {
                o[j * so] = f(a[j * sa], b[j * sb], c[j * sc]);
            }
        }
    });
}

// Fills `out` (a host tensor or a view into one, of element type Out) with f of 1 to 3 inputs of element
// types X, Y, Z, which broadcast to out's shape. Runs the SIMD or the scalar loop on `threads` threads.
template <class Out, class X, class F>
void cpu_map(const Tensor& out, int threads, bool simd, F f, const Tensor& x) {
    const MapLoop loop = map_loop(out, {&x});
    if (simd) {
        map_run<true>(loop, threads, data<Out>(out) - out.offset, data<const X>(x) - x.offset, f);
    } else {
        map_run<false>(loop, threads, data<Out>(out) - out.offset, data<const X>(x) - x.offset, f);
    }
}

template <class Out, class X, class Y, class F>
void cpu_map(const Tensor& out, int threads, bool simd, F f, const Tensor& x, const Tensor& y) {
    const MapLoop loop = map_loop(out, {&x, &y});
    Out* o = data<Out>(out) - out.offset;
    const X* a = data<const X>(x) - x.offset;
    const Y* b = data<const Y>(y) - y.offset;
    if (simd) {
        map_run<true>(loop, threads, o, a, b, f);
    } else {
        map_run<false>(loop, threads, o, a, b, f);
    }
}

template <class Out, class X, class Y, class Z, class F>
void cpu_map(const Tensor& out, int threads, bool simd, F f, const Tensor& x, const Tensor& y, const Tensor& z) {
    const MapLoop loop = map_loop(out, {&x, &y, &z});
    Out* o = data<Out>(out) - out.offset;
    const X* a = data<const X>(x) - x.offset;
    const Y* b = data<const Y>(y) - y.offset;
    const Z* c = data<const Z>(z) - z.offset;
    if (simd) {
        map_run<true>(loop, threads, o, a, b, c, f);
    } else {
        map_run<false>(loop, threads, o, a, b, c, f);
    }
}

// Writes `value` to every element of `out` (a host tensor or a view into one), reading nothing.
template <class T>
void cpu_fill(const Tensor& out, int threads, T value) {
    T* o = data<T>(out) - out.offset;
    for_segments(map_loop(out, {}), threads, [&](int64_t count, const int64_t* at, const int64_t* step) {
        for (int64_t j = 0; j < count; ++j) {
            o[at[0] + j * step[0]] = value;
        }
    });
}

// ---- reductions ----

// A reduction of x over some axes: each output element (row-major over the kept axes) reads `n` input
// elements `stride` apart from its own start. `x` is the input or, when the reduced axes cannot be read as
// one strided run, a contiguous copy with them last. `loop` maps (out, x restricted to the kept axes).
struct ReduceLoop {
    Tensor x;
    MapLoop loop;
    int64_t n = 1;
    int64_t stride = 0;
    int64_t outputs = 1;
};

// `axes` are normalized and distinct (any order); the output has the kept axes, or every axis with the
// reduced ones of size 1 when keepdim. out must be a contiguous host tensor of that shape.
ReduceLoop reduce_loop(const Tensor& x, const std::vector<int>& axes, const Tensor& out);
Shape reduced_shape(const Shape& shape, const std::vector<int>& axes, bool keepdim);

// A reducer over elements of type T, an object (so it may carry a scale): an accumulator, how one element
// joins it (with its index in the run, for argmax), how the partial accumulators of consecutive chunks
// combine (left first), and the output value. With `sum_like`, add is acc += term(v), which lets the SIMD
// version vectorize.
//   struct R { using Acc = ...; using Out = ...; static constexpr bool sum_like = ...;
//              Acc init() const; void add(Acc&, T, int64_t index) const; void merge(Acc&, const Acc&) const;
//              Out finish(const Acc&) const; Acc term(T) const;  // term only if sum_like
//   };
template <class R, class T>
typename R::Acc reduce_run(const R& r, const T* p, int64_t first, int64_t n, int64_t stride, bool simd) {
    typename R::Acc acc = r.init();
    if constexpr (R::sum_like) {
        if (simd) {
MF_OMP_SIMD(reduction(+ : acc))
            for (int64_t j = 0; j < n; ++j) {
                acc += r.term(p[j * stride]);
            }
        } else {
            MF_NO_VECTORIZE
            for (int64_t j = 0; j < n; ++j) {
                acc += r.term(p[j * stride]);
            }
        }
    } else {
        for (int64_t j = 0; j < n; ++j) {
            r.add(acc, p[j * stride], first + j);
        }
    }
    return acc;
}

// Runs reducer r over every output. Many outputs: threads take whole outputs. Few outputs over long runs:
// each run is cut into chunks reduced in parallel and merged in order.
template <class R, class T>
void reduce_all(const ReduceLoop& loop, int threads, bool simd, const R& r, typename R::Out* out) {
    const T* x = data<const T>(loop.x) - loop.x.offset; // the loop's offsets include the view's own
    if (loop.outputs >= threads || loop.n < 32768) {
        for_segments(loop.loop, threads, [&](int64_t count, const int64_t* at, const int64_t* step) {
            for (int64_t j = 0; j < count; ++j) {
                out[at[0] + j * step[0]] = r.finish(reduce_run(r, x + at[1] + j * step[1], 0, loop.n, loop.stride, simd));
            }
        });
        return;
    }
    const int64_t chunks = int64_t(threads) * 4;
    const int64_t per_chunk = (loop.n + chunks - 1) / chunks;
    // One slot per chunk, each its own object: a std::vector<bool> (the logical reducers' Acc) packs them
    // into bits, and threads writing neighbouring chunks would write the same word at once.
    struct Slot {
        typename R::Acc value;
    };
    std::vector<Slot> partial(static_cast<size_t>(chunks));
    for_segments(loop.loop, 1, [&](int64_t count, const int64_t* at, const int64_t* step) {
        const int team = threads; // a local: MSVC's OpenMP does not see a lambda's captures in clauses
        for (int64_t j = 0; j < count; ++j) {
            const T* base = x + at[1] + j * step[1];
#pragma omp parallel for num_threads(team) schedule(static)
            for (int64_t c = 0; c < chunks; ++c) {
                const int64_t first = c * per_chunk, last = std::min(loop.n, first + per_chunk);
                partial[size_t(c)].value =
                    first < last ? reduce_run(r, base + first * loop.stride, first, last - first, loop.stride, simd) : r.init();
            }
            typename R::Acc acc = partial[0].value;
            for (int64_t c = 1; c < chunks; ++c) {
                r.merge(acc, partial[size_t(c)].value);
            }
            out[at[0] + j * step[0]] = r.finish(acc);
        }
    });
}

} // namespace mensurflow
