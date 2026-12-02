// CPU shape kernels over contiguous float32 buffers: remapping copies (flip, roll, repeat, reflect
// and replicate padding), lower/upper triangles, writes into a strided view (the scatter half of
// select_scatter, slice_scatter and the view gradients), sum_to_shape and arange.
//
// Every kernel has a `_sequential` version (one thread, the correctness baseline) and a `_parallel`
// one built on parallel_for (parallel.hpp). Both run the same loop body over the same items; the
// parallel one only hands disjoint items to different threads, and sum_to_shape splits its sums into
// blocks fixed by the shape, so the two give the same bits at every thread count.
//
// Callers (src/ops) have validated the shapes, so the kernels do no checking of their own.
#pragma once

#include <cstdint>

namespace mensurflow::cpu {

// A copy in which each output coordinate reads one input coordinate, chosen per dimension:
//   out[c_0, ..., c_{ndim-1}, k] = x[maps[0][c_0], ..., maps[ndim-1][c_{ndim-1}], k]
// for k in [0, inner): the trailing `inner` elements are copied as one contiguous block. flip,
// roll, repeat and reflect/replicate padding are all such copies (their maps are reversals,
// rotations, tilings and mirrored or clamped edges). Along the last mapped dimension the map is
// cut into runs that step by +1 (one memcpy), -1 (reversed blocks) or 0 (one block repeated), so a
// copy is a few memcpy calls per output row. ndim >= 1; maps[d] has out_shape[d] entries, each in
// [0, in_shape[d]).
struct Remap {
    int ndim = 0;
    const std::int64_t* in_shape = nullptr;
    const std::int64_t* out_shape = nullptr;
    const std::int64_t* const* maps = nullptr;
    std::int64_t inner = 1;
};

void remap_f32_sequential(const float* x, float* out, const Remap& remap);
void remap_f32_parallel(const float* x, float* out, const Remap& remap);

// batch matrices of [rows, cols]: lower (upper == false) keeps x[i][j] where j <= i + diagonal,
// upper keeps j >= i + diagonal; everything else becomes +0.
void triangle_f32_sequential(const float* x, float* out, std::int64_t batch, std::int64_t rows,
                             std::int64_t cols, std::int64_t diagonal, bool upper);
void triangle_f32_parallel(const float* x, float* out, std::int64_t batch, std::int64_t rows,
                           std::int64_t cols, std::int64_t diagonal, bool upper);

// out = x (n elements; zeros when x is null), then the contiguous `src` of `shape` is written into
// the strided view of out that starts at element `offset` and has `strides` (in elements). The
// view must not overlap itself (no stride 0 on a dimension longer than 1), which holds for select,
// slice and diagonal.
void scatter_view_f32_sequential(const float* x, const float* src, float* out, std::int64_t n,
                                 std::int64_t offset, const std::int64_t* shape,
                                 const std::int64_t* strides, int ndim);
void scatter_view_f32_parallel(const float* x, const float* src, float* out, std::int64_t n,
                               std::int64_t offset, const std::int64_t* shape,
                               const std::int64_t* strides, int ndim);

// Sums the contiguous x of `shape` (ndim >= 1) down to `target`, which has the same rank and in
// each dimension either the same size or 1 (a dimension of size 1 is summed over). Sums are taken
// in double, over blocks fixed by the shape, and rounded to float once.
void sum_to_shape_f32_sequential(const float* x, float* out, const std::int64_t* shape,
                                 const std::int64_t* target, int ndim);
void sum_to_shape_f32_parallel(const float* x, float* out, const std::int64_t* shape,
                               const std::int64_t* target, int ndim);

// out[i] = start + i * step, computed in double and rounded once (float32), or exactly (int64).
void arange_f32_sequential(float* out, std::int64_t n, double start, double step);
void arange_f32_parallel(float* out, std::int64_t n, double start, double step);
void arange_i64_sequential(std::int64_t* out, std::int64_t n, std::int64_t start,
                           std::int64_t step);
void arange_i64_parallel(std::int64_t* out, std::int64_t n, std::int64_t start, std::int64_t step);

} // namespace mensurflow::cpu
