// The CPU backend: detection, and one entry function per op (blas/<op>.cpp). A gemm that leaves threads and
// simd unset runs the system BLAS when the build has one (cblas.hpp); otherwise our kernels run. They read
// tensors through their strides, so views (transposes) need no copy, and run in one of four modes: single-
// or multi-threaded, each with or without SIMD.
#pragma once

#include <mensurflow/blas/dot.hpp>
#include <mensurflow/blas/gemm.hpp>
#include <mensurflow/kernel.hpp>

#include "ops/elementwise/elementwise.hpp"
#include "ops/reduction/reduction.hpp"

#include <cstdint>
#include <string>

// Keeps the compiler from vectorizing a loop, so the scalar mode really is scalar and the SIMD speedup
// measured against it is ours, not the compiler's.
#if defined(__clang__)
#define MF_NO_VECTORIZE _Pragma("clang loop vectorize(disable) interleave(disable)")
#elif defined(__GNUC__) && __GNUC__ >= 14
#define MF_NO_VECTORIZE _Pragma("GCC novector")
#elif defined(_MSC_VER)
#define MF_NO_VECTORIZE __pragma(loop(no_vector))
#else
#define MF_NO_VECTORIZE
#endif

namespace mensurflow {

// ---- Detection ----

std::string cpu_name(); // e.g. "Apple M3 Pro", "AMD Ryzen 9 5900X 12-Core Processor"; "CPU" if unknown
// `#pragma omp simd ...`, except on MSVC, whose OpenMP takes simd only with /openmp:experimental (which
// drops the rest of /openmp:llvm); its own vectorizer handles these loops there.
#define MF_PRAGMA(text) _Pragma(#text)
#ifdef _MSC_VER
#define MF_OMP_SIMD(...)
#else
#define MF_OMP_SIMD(...) MF_PRAGMA(omp simd __VA_ARGS__)
#endif

int cpu_threads();      // hardware threads, the most a kernel uses
// The threads a kernel uses when the call does not set them: one per `per_thread` units of work, from 1 to
// cpu_threads(). Starting and joining a thread costs microseconds, so small work runs on fewer threads.
int cpu_default_threads(int64_t work, int64_t per_thread);
// The threads of a call whose how is the shared Kernel: how.threads when set (checked against the
// hardware), else cpu_default_threads. And whether it uses SIMD: on unless turned off.
int threads_for(const Kernel& how, int64_t work, int64_t per_thread);
bool simd_for(const Kernel& how);

// ---- Ops: one file per op in blas/ ----
//
// The controller (src/ops/<group>/<op>.cpp) has checked every argument and chosen the CPU; it passes the
// user's arguments on unchanged, and these functions do everything else: read pointers and strides, pick
// the thread count and the scalar or SIMD kernel, and make the result. Each kernel is OpenMP on `threads`
// threads (1 = single-threaded); the SIMD one adds `simd` to its directive, the scalar one turns the
// compiler's own vectorization off (MF_NO_VECTORIZE).

Tensor cpu_dot(const Tensor& x, const Tensor& y, const DotKernel& how);
Tensor cpu_gemm(const Tensor& a, const Tensor& b, const Tensor* c, const GemmParams& what, const GemmKernel& how);

// ---- Ops outside BLAS: one file per group (elementwise/, reduction/, ...) ----
//
// The same contract, with the shared Kernel (threads, simd) as the how. Most are built on the loops in
// loop.hpp; `how.device` is the CPU.

// Elementwise ops write `out`: a host tensor of the result's shape and dtype, or a view into one (concat
// writes each input into a slice of its output). The inputs broadcast to out's shape.
void cpu_unary(UnaryOp op, const Tensor& out, const Tensor& x, float a, float b, const Kernel& how);
void cpu_binary(BinaryOp op, const Tensor& out, const Tensor& x, const Tensor& y, float a, float b, const Kernel& how);
void cpu_where(const Tensor& out, const Tensor& condition, const Tensor& x, const Tensor& y, const Kernel& how);
void cpu_cast(const Tensor& out, const Tensor& x, const Kernel& how); // to out.dtype

// Movement ops that read index tensors (src/backends/cpu/movement/): `out` is a new contiguous host tensor
// of the result's shape; x may be a view. Indices may be negative (from the end); out of range throws.
void cpu_triangle(const Tensor& out, const Tensor& x, int64_t diagonal, bool upper, const Kernel& how);
void cpu_gather(const Tensor& out, const Tensor& x, const Tensor& indices, int axis, const Kernel& how);
void cpu_index_select(const Tensor& out, const Tensor& x, const Tensor& indices, int axis, const Kernel& how);
void cpu_reverse_sequence(const Tensor& out, const Tensor& x, const Tensor& lengths, int seq_axis, int batch_axis,
                          const Kernel& how);

// Reduces x over `axes` (normalized, distinct) into the contiguous host tensor out, whose elements are the
// kept axes in order (keepdim's 1s don't matter). Sums of f32 are multiplied by scale (mean). out's dtype:
// i64 for integer sums and products and arg ops, bool for any/all, else x's.
void cpu_reduce(ReduceOp op, const Tensor& out, const Tensor& x, const std::vector<int>& axes, double scale,
                const Kernel& how);
// Indexing primitives (src/backends/cpu/indexing/). out is a contiguous host tensor; offsets are checked
// element offsets into out (put) or into packed x (take).
//   scatter: out[c with c[axis] = index[c]] (op)= src[c] for every c of index_shape (row-major index values).
//   take:    row r of out (inner elements) = x[offsets[r] ...]
//   put:     out[offsets[r] ...] (+)= row r of values, in order
//   unique:  the sorted distinct values of x, where each element went, and how often each occurs
enum class ScatterMode { assign, sum, prod, mean, amax, amin };
void cpu_scatter(const Tensor& out, int axis, const std::vector<int64_t>& index, const Shape& index_shape, const Tensor& src,
                 ScatterMode mode, bool include_self);
void cpu_take(const Tensor& out, const Tensor& x, const std::vector<int64_t>& offsets, int64_t inner, const Kernel& how);
void cpu_put(const Tensor& out, const std::vector<int64_t>& offsets, const Tensor& values, int64_t inner, bool accumulate,
             const Kernel& how);
void cpu_unique(const Tensor& x, Tensor& values, Tensor& inverse, Tensor& counts);

// Sorting and search (src/backends/cpu/sort/): values and indices (i64) are x's shape; out has values' shape.
void cpu_sort(const Tensor& values, const Tensor& indices, const Tensor& x, int axis, bool descending, const Kernel& how);
void cpu_search(const Tensor& out, const Tensor& sorted, const Tensor& values, bool right, const Kernel& how);

// Running sums or products along axis into out (x's shape; f32 for f32, else i64).
void cpu_scan(bool product, const Tensor& out, const Tensor& x, int axis, bool reverse, const Kernel& how);

} // namespace mensurflow
