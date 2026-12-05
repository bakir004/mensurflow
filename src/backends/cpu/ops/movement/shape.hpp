// CPU shape kernels over contiguous float32 buffers: remapping copies (flip, roll, repeat, reflect
// and replicate padding), lower/upper triangles, writes into a strided view (the scatter half of
// select_scatter, slice_scatter and the view gradients), sum_to_shape and arange; and from the
// 2026-12-01 plan depth_to_space / space_to_depth, space_to_batch / batch_to_space,
// reverse_sequence and the byte copy of bitcast.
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

// ---- 2026-12-01 plan ---------------------------------------------------------------------------

// depth_to_space: x [n, c * b * b, h, w] -> out [n, c, h * b, w * b] with
//   out[s, k, i * b + p, j * b + q] = x[s, channel(k, p, q), i, j]
// where channel is (p * b + q) * c + k in DCR order (ONNX's default, TensorFlow) and
// k * b * b + p * b + q in CRD order (torch.pixel_shuffle). One task per output row.
void depth_to_space_f32_sequential(const float* x, float* out, std::int64_t n, std::int64_t c,
                                   std::int64_t h, std::int64_t w, std::int64_t b, bool crd);
void depth_to_space_f32_parallel(const float* x, float* out, std::int64_t n, std::int64_t c,
                                 std::int64_t h, std::int64_t w, std::int64_t b, bool crd);

// space_to_depth, the inverse: x [n, c, h * b, w * b] -> out [n, c * b * b, h, w] with the same
// channel order (CRD is torch.pixel_unshuffle).
void space_to_depth_f32_sequential(const float* x, float* out, std::int64_t n, std::int64_t c,
                                   std::int64_t h, std::int64_t w, std::int64_t b, bool crd);
void space_to_depth_f32_parallel(const float* x, float* out, std::int64_t n, std::int64_t c,
                                 std::int64_t h, std::int64_t w, std::int64_t b, bool crd);

// The geometry of space_to_batch / batch_to_space with m blocked dimensions. The unblocked tensor
// (x of space_to_batch, out of batch_to_space) is [batch, middle, space[0], ..., space[m-1], inner]
// and the blocked one is [prod(block) * batch, middle, blocked[0], ..., blocked[m-1], inner];
// `before` holds the padding (space_to_batch) or crop (batch_to_space) at the start of each
// blocked dimension, so blocked position t with block offset o is unblocked position
// t * block + o - before. Batch index o * batch + s of the blocked tensor holds block offset o
// (row-major over the m offsets) of sample s, as TensorFlow's space_to_batch_nd.
struct SpaceBatch {
    int m = 0;
    std::int64_t batch = 0, middle = 1, inner = 1;
    const std::int64_t* space = nullptr;
    const std::int64_t* blocked = nullptr;
    const std::int64_t* block = nullptr;
    const std::int64_t* before = nullptr;
};

// out = the blocked tensor; positions that fall into the padding are +0.
void space_to_batch_f32_sequential(const float* x, float* out, const SpaceBatch& g);
void space_to_batch_f32_parallel(const float* x, float* out, const SpaceBatch& g);
// out = the unblocked tensor (the cropped positions of x are dropped).
void batch_to_space_f32_sequential(const float* x, float* out, const SpaceBatch& g);
void batch_to_space_f32_parallel(const float* x, float* out, const SpaceBatch& g);

// reverse_sequence: x seen as [outer, a, middle, b, inner], where a and b are the sequence and batch
// axes in their order (seq_first: a is the sequence axis). For batch entry j the first lengths[j]
// sequence positions are reversed and the rest copied: position t reads lengths[j] - 1 - t when
// t < lengths[j], else t. 0 <= lengths[j] <= sequence length.
void reverse_sequence_f32_sequential(const float* x, const std::int64_t* lengths, float* out,
                                     std::int64_t outer, std::int64_t a, std::int64_t middle,
                                     std::int64_t b, std::int64_t inner, bool seq_first);
void reverse_sequence_f32_parallel(const float* x, const std::int64_t* lengths, float* out,
                                   std::int64_t outer, std::int64_t a, std::int64_t middle,
                                   std::int64_t b, std::int64_t inner, bool seq_first);

// bitcast: `bytes` bytes copied unchanged (any dtype, so the values keep their bits).
void copy_bytes_sequential(const void* x, void* out, std::int64_t bytes);
void copy_bytes_parallel(const void* x, void* out, std::int64_t bytes);

} // namespace mensurflow::cpu
