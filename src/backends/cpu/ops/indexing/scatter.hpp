// CPU scatter-type kernels over contiguous buffers: the backward passes of gather and index_select,
// scatter and scatter_reduce, index_put (also scatter_nd), the boolean-mask ops, nonzero and
// hardmax; and from the 2026-12-01 plan gather_nd's row copy, as_strided's gradient and unique.
//
// Every kernel has a `_sequential` version (one thread, the correctness baseline) and a `_parallel`
// one built on parallel_for (parallel.hpp). A write target is always owned by one task, and every
// target combines its contributions in input order (index order along the axis, or row-major order
// of the index tensor), so both versions give the same bits at every thread count, duplicates
// included. Callers (src/ops) have validated shapes and indices.
#pragma once

#include <cstdint>

namespace mensurflow::cpu {

// ---- index_select backward (index_add) ------------------------------------------------------

// out [outer, axis, inner] = 0, then out[o, indices[j], i] += gradient[o, j, i] for j in
// [0, count). Repeated indices add up in j order.
void index_add_f32_sequential(const float* gradient, const std::int64_t* indices, float* out,
                              std::int64_t outer, std::int64_t axis, std::int64_t count,
                              std::int64_t inner);
void index_add_f32_parallel(const float* gradient, const std::int64_t* indices, float* out,
                            std::int64_t outer, std::int64_t axis, std::int64_t count,
                            std::int64_t inner);

// ---- gather_nd (gather_rows) -------------------------------------------------------------------

// out [count, inner]: row j is row rows_of[j] of x [rows, inner]. gather_nd addresses whole rows
// of x seen as [product of the indexed dimensions, rest], so it is this copy once the host has
// turned each index tuple into a row number. Long rows are cut into pieces, so even one row is
// shared between threads.
void gather_rows_f32_sequential(const float* x, const std::int64_t* rows_of, float* out,
                                std::int64_t count, std::int64_t inner);
void gather_rows_f32_parallel(const float* x, const std::int64_t* rows_of, float* out,
                              std::int64_t count, std::int64_t inner);

// ---- as_strided backward (strided_add) ----------------------------------------------------------

// out (n elements) = 0, then out[offset + sum_d i_d * strides[d]] += gradient[i] for every position
// i of the contiguous gradient of `shape` (row-major), in that order. Strides are >= 0 and every
// target lies in [0, n). A view that does not overlap itself writes each target once. One that does
// (a stride 0, or strides that step on each other, as sliding windows) lists, for every chunk of
// 16K targets, the rows of the last dimension that touch it (a stable counting sort over fixed
// blocks of rows), and one task per chunk adds those rows' elements in row order; so every target
// still adds its contributions in row-major order and the bits do not depend on the thread count.
void strided_add_f32_sequential(const float* gradient, float* out, std::int64_t n,
                                std::int64_t offset, const std::int64_t* shape,
                                const std::int64_t* strides, int ndim);
void strided_add_f32_parallel(const float* gradient, float* out, std::int64_t n,
                              std::int64_t offset, const std::int64_t* shape,
                              const std::int64_t* strides, int ndim);

// ---- scatter, scatter_reduce, gather backward ---------------------------------------------------

enum class ScatterReduce { Assign, Sum, Prod, Mean, Amax, Amin };

// The shapes of a scatter along `axis`: the index tensor (also the region of src that is read),
// the output (= x) and src, all of rank ndim, contiguous. index_shape[d] <= out_shape[d] for
// d != axis and index_shape[d] <= src_shape[d] for every d.
struct ScatterShape {
    int ndim = 0;
    int axis = 0;
    const std::int64_t* index_shape = nullptr;
    const std::int64_t* out_shape = nullptr;
    const std::int64_t* src_shape = nullptr;
};

// out = x (or zeros when x is null); then, for every position p of the index tensor in row-major
// order, the element of out at p with its axis coordinate replaced by index[p] is combined with
// src[p]:
//   Assign       out = src (a later position overwrites an earlier one)
//   Sum, Prod    out += src, out *= src
//   Mean         the mean of the contributions (and of x, with include_self)
//   Amax, Amin   the largest / smallest contribution; a NaN wins (it propagates)
// With include_self == false the elements that receive a contribution start from the reduction's
// identity instead of x (Mean then averages only the contributions); untouched elements keep x.
void scatter_f32_sequential(const float* x, const std::int64_t* index, const float* src, float* out,
                            const ScatterShape& shape, ScatterReduce reduce, bool include_self);
void scatter_f32_parallel(const float* x, const std::int64_t* index, const float* src, float* out,
                          const ScatterShape& shape, ScatterReduce reduce, bool include_self);

// ---- index_put -------------------------------------------------------------------------------

// out [rows, inner] = x, then row rows_of[b] of out is set to (or, with accumulate, has added) row
// b of values [count, inner], for b in order: with duplicates the last row wins, or all of them add
// up in b order.
void index_put_f32_sequential(const float* x, const std::int64_t* rows_of, const float* values,
                              float* out, std::int64_t rows, std::int64_t count, std::int64_t inner,
                              bool accumulate);
void index_put_f32_parallel(const float* x, const std::int64_t* rows_of, const float* values,
                            float* out, std::int64_t rows, std::int64_t count, std::int64_t inner,
                            bool accumulate);

// ---- dynamic output size: masked_select, masked_scatter, nonzero ----------------------------

// Ops whose output size depends on the data run in two passes. The first counts the selected
// elements in fixed blocks of mask_block elements and writes the exclusive prefix sums of the
// counts, offsets[0 .. blocks] (offsets[blocks] is the total); the caller then allocates the
// output and the second pass writes each block's elements from its offset on.
constexpr std::int64_t mask_block = 1 << 16;

inline std::int64_t mask_blocks(std::int64_t n) { return (n + mask_block - 1) / mask_block; }

// Selected: a nonzero byte (Bool) or a value that is not zero (float32; NaN counts, -0 does not).
void count_selected_u8_sequential(const std::uint8_t* mask, std::int64_t n, std::int64_t* offsets);
void count_selected_u8_parallel(const std::uint8_t* mask, std::int64_t n, std::int64_t* offsets);
void count_selected_f32_sequential(const float* x, std::int64_t n, std::int64_t* offsets);
void count_selected_f32_parallel(const float* x, std::int64_t n, std::int64_t* offsets);

// out[k] = the k-th x[i] with mask[i] set, in index order.
void masked_select_f32_sequential(const float* x, const std::uint8_t* mask,
                                  const std::int64_t* offsets, float* out, std::int64_t n);
void masked_select_f32_parallel(const float* x, const std::uint8_t* mask,
                                const std::int64_t* offsets, float* out, std::int64_t n);

// out[i] = mask[i] ? source[k] : x[i], where k counts the set mask elements before i.
void masked_scatter_f32_sequential(const float* x, const std::uint8_t* mask, const float* source,
                                   const std::int64_t* offsets, float* out, std::int64_t n);
void masked_scatter_f32_parallel(const float* x, const std::uint8_t* mask, const float* source,
                                 const std::int64_t* offsets, float* out, std::int64_t n);

// out [count, ndim]: the coordinates of each selected element of the tensor of `shape`, in
// row-major order. The Bool and float32 versions select as count_selected does.
void nonzero_u8_sequential(const std::uint8_t* mask, const std::int64_t* shape, int ndim,
                           const std::int64_t* offsets, std::int64_t* out);
void nonzero_u8_parallel(const std::uint8_t* mask, const std::int64_t* shape, int ndim,
                         const std::int64_t* offsets, std::int64_t* out);
void nonzero_f32_sequential(const float* x, const std::int64_t* shape, int ndim,
                            const std::int64_t* offsets, std::int64_t* out);
void nonzero_f32_parallel(const float* x, const std::int64_t* shape, int ndim,
                          const std::int64_t* offsets, std::int64_t* out);

// ---- unique (dynamic output size, after a sort) -------------------------------------------------

// The two passes of unique over the n values of x sorted ascending (cpu::sort_f32_*: NaN last,
// -0 == +0, stable). A run is a stretch of equal values; every NaN is a run of its own (NaN != NaN,
// as torch.unique). count_unique writes the exclusive prefix sums of the run starts per block of
// mask_block values, offsets[0 .. blocks], so offsets[blocks] is the number of unique values.
void count_unique_f32_sequential(const float* sorted, std::int64_t n, std::int64_t* offsets);
void count_unique_f32_parallel(const float* sorted, std::int64_t n, std::int64_t* offsets);

// The writing pass: values[k] = the first value of run k (its bits: the first in input order, since
// the sort is stable), counts[k] = its length, and inverse[order[i]] = the run of sorted position i
// (order[i] is the input position of sorted value i, so inverse has x's layout). Each block starts
// at its prefix-sum offset, and inverse gets each element once.
void unique_f32_sequential(const float* sorted, const std::int64_t* order,
                           const std::int64_t* offsets, std::int64_t n, float* values,
                           std::int64_t* inverse, std::int64_t* counts);
void unique_f32_parallel(const float* sorted, const std::int64_t* order,
                         const std::int64_t* offsets, std::int64_t n, float* values,
                         std::int64_t* inverse, std::int64_t* counts);

// ---- hardmax ---------------------------------------------------------------------------------

// x and out are [outer, length, inner]; along the middle dimension out is 1 at the position of the
// largest value and 0 elsewhere. Ties choose the first position; a NaN beats every number and the
// first NaN is chosen (argmax's rules). length >= 1.
void hardmax_f32_sequential(const float* x, float* out, std::int64_t outer, std::int64_t length,
                            std::int64_t inner);
void hardmax_f32_parallel(const float* x, float* out, std::int64_t outer, std::int64_t length,
                          std::int64_t inner);

} // namespace mensurflow::cpu
