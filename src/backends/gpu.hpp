// The GPU side of the ops outside BLAS, the same for every GPU. Each function builds the dispatches of our
// kernels (src/backends/kernels/, each written once for GLSL, MSL and CUDA) and runs them on how.device's
// backend (gpu_launch): Metal, Vulkan or CUDA, or not_implemented when that backend is not built. The
// controllers (src/ops/) call these after their checks; inputs are already on how.device, and outputs are
// contiguous tensors made there (output_on) unless a function says otherwise. Every dtype runs (f32, i32,
// i64, bool), as on the CPU.
#pragma once

#include "backends/launch.hpp"
#include "ops/elementwise/elementwise.hpp"
#include "ops/reduction/reduction.hpp"
#include "tensor/layout.hpp"

#include <mensurflow/blas/gemm.hpp>
#include <mensurflow/device.hpp>
#include <mensurflow/tensor.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace mensurflow {

enum class ScatterMode;

// ---- launching ----

// Runs `call` on the device's backend.
void gpu_launch(const GpuCall& call, Device device);

// GpuLaunch (tensor/layout.hpp) from Kernel's block and items, with the defaults filled in. A block the
// device cannot run throws std::invalid_argument (to the tuner, an invalid point).
GpuLaunch map_launch(const Kernel& how);    // items default 1
GpuLaunch reduce_launch(const Kernel& how); // items default 16: runs are split into pieces of 4096
uint32_t map_groups(uint32_t n, GpuLaunch launch, uint32_t most); // workgroups for n elements, at most `most`
[[noreturn]] void block_too_large(const char* op, uint32_t block, uint64_t most, Device device);
// The most threads a workgroup of call's kernel can have on device (Metal: per pipeline, fewer for kernels
// that use many registers), for ops that pick large blocks themselves.
uint32_t gpu_block_limit(const GpuCall& call, Device device);

// ---- index errors ----
// A kernel cannot throw. One that finds an index out of range writes its op's code (gpu_check_code) into
// the device's status word (gpu_status, bound to the kernel), and gpu_check_errors throws
// std::invalid_argument naming the op the next time values come back to the host (host_values,
// synchronize): the GPU's results are only known then, as with CUDA's own asynchronous errors.
uint32_t gpu_check_code(const char* op);
const Tensor& gpu_status(Device device);
void gpu_check_errors(Device device);

// ---- elementwise ----

// out (made by output_on, or a view into one) = op(x[, y]) with the inputs broadcast to out's shape.
void gpu_unary(UnaryOp op, const Tensor& out, const Tensor& x, float a, float b, const Kernel& how);
void gpu_binary(BinaryOp op, const Tensor& out, const Tensor& x, const Tensor& y, float a, float b, const Kernel& how);
void gpu_cast(const Tensor& out, const Tensor& x, const Kernel& how); // to out.dtype, as cpu_cast
void gpu_where(const Tensor& out, const Tensor& condition, const Tensor& x, const Tensor& y, const Kernel& how);

// out (1-d) = start + i * step: f32 in f32 arithmetic, integers in 64-bit integers.
void gpu_arange(const Tensor& out, double start, double step, const Kernel& how);
// out from (seed, i) as src/ops/random/random.cpp: kind 1 uniform in [a, b), 2 normal (mean a, stddev b),
// 3 bernoulli (bool out, probability a), 4 the raw 64-bit hash (i64 out: randperm's sort keys).
void gpu_random(int kind, const Tensor& out, uint64_t seed, float a, float b, const Kernel& how);

// ---- reductions ----

// Reduces x over `axes` into the contiguous out (any ReduceOp; out's dtype as cpu_reduce; scale for mean).
// x's reduced axes must be one strided run (reduced_run); the controller copies them into one first. Few
// outputs over long runs take two passes: the runs are cut into pieces, then the pieces are reduced.
void gpu_reduce(ReduceOp op, const Tensor& out, const Tensor& x, const std::vector<int>& axes, float scale, const Kernel& how);

// x·y of two f32 vectors as a 0-d tensor on how.device (Metal or Vulkan): the dot kernel's partial sums, one
// per workgroup of how.block threads adding how.items elements each, then the reduce kernel adds them up.
Tensor gpu_dot(const Tensor& x, const Tensor& y, const Kernel& how);

// How long a slice of k each workgroup of a gemm takes (0: all of it), for a result of `tiles` output tiles
// with no C to add: few tiles over a long k would leave most of the GPU idle (a weight gradient: 32 × 27
// over 65536), so k is cut into up to 64 slices of at least 256, a multiple of bk, for about 256
// workgroups; the slices' products are then summed by the reduce kernel (gpu_sum_slices).
int64_t gemm_k_split(int64_t tiles, int64_t k, int64_t bk, bool use_c);
// out [batch, m, n] (contiguous) = alpha · the sums of partial [batch · slices, m, n] over each batch's slices.
void gpu_sum_slices(const Tensor& out, const Tensor& partial, int64_t slices, float alpha, Device device);

// out = alpha·op(A)·op(B) + beta·C on the SIMD-group matrix units of an Apple GPU (kernels/gemm.h): A and B
// 2-d views of any strides, C null or a [m, n] or [n] view; or A and B [batch, ·, ·] (no C) into
// [batch, m, n]. f32. Only for a Metal device whose context has simdgroup_matrix.
Tensor gpu_gemm(const Tensor& a, const Tensor& b, const Tensor* c, const GemmParams& what, Device device);

// alpha·op(A)·x + beta·y (y optional) as a new [m] tensor on `device`, with the gemv kernel: a workgroup per
// output when op(A)'s rows are contiguous, 32 outputs per workgroup when its columns are. f32; A any 2-d view.
Tensor gpu_gemv(const Tensor& a, bool trans_a, const Tensor& x, const Tensor* y, float alpha, float beta, Device device);

// A + alpha·x·yᵀ as a new contiguous [m, n] tensor on `device`, in one pass over A (the ger kernel). f32.
Tensor gpu_ger(float alpha, const Tensor& x, const Tensor& y, const Tensor& a, Device device);

// An op over each row of the contiguous x viewed as [numel / n, n] (the rows kernel), as a new tensor of x's
// shape on how.device. What the op is and how a norm's weight and bias are indexed is in kernels/rows.h.
// var and std give one value per row, [numel / n] (eps is their scale 1 / (n - correction)).
enum class RowsOp { softmax, log_softmax, layer_norm, rms_norm, var, std };
struct RowsWeights {
    const Tensor* weight = nullptr; // contiguous, or null
    const Tensor* bias = nullptr;
    int64_t groups = 1, per = 0, inner = 1; // channel of element j of row r: (r % groups)·per + j / inner
    int64_t causal_l = 0, causal_shift = 0; // softmax with causal_l > 0: row r sees j <= r % causal_l + causal_shift
};
// step > 1: the rows run across memory, element j of row r at (r / step)·n·step + r % step + j·step (softmax
// and log_softmax along an axis with `step` elements after it).
Tensor gpu_rows(RowsOp op, const Tensor& x, int64_t n, const RowsWeights& weights, float eps, const Kernel& how,
                int64_t step = 1);

// Running sums or products along axis of the contiguous x into out (as cpu_scan).
void gpu_scan(bool product, const Tensor& out, const Tensor& x, int axis, bool reverse, const Kernel& how);

// ---- indexing ----

// The index space of a gather or scatter (gather.h, scatter.h): element c of `shape` reads (gather) or
// writes (scatter) the target at target_offset + sum of c[d] * target_strides[d] + v * axis_stride, where
// v is the index at index_offset + sum of c[d] * index_strides[d], checked against axis_size (negative from
// the end when wrap). A scatter's values are at source_offset + sum of c[d] * source_strides[d].
struct GpuIndexing {
    Shape shape;
    Strides target_strides, index_strides, source_strides;
    int64_t target_offset = 0, index_offset = 0, source_offset = 0;
    int64_t axis_stride = 0, axis_size = 0;
    bool wrap = true;
    const char* op = ""; // named in an index error
};

// Along one axis of `target` by an index tensor of the same rank (torch.gather and scatter): the space is
// the index's shape, the target's strides with `axis` picked by the index.
GpuIndexing along_axis(const char* op, const Tensor& target, int axis, const Tensor& indices, bool wrap);
// Rows of `inner` elements of the contiguous `target`, picked by element offsets [rows...] (i64): the
// space is offsets' shape followed by inner.
GpuIndexing by_offsets(const char* op, const Tensor& target, const Tensor& offsets, int64_t inner);

// out (the contiguous result, at.shape) = x read at the space's targets.
void gpu_gather(const Tensor& out, const Tensor& x, const Tensor& indices, const GpuIndexing& at, const Kernel& how);
// out (a contiguous tensor already holding its starting values) gets the source (null: `value` when fill
// is 1, the mode's identity when fill is 2) written at the space's targets, combined by mode (not mean).
void gpu_scatter(const Tensor& out, const Tensor* source, const Tensor& indices, const GpuIndexing& at, ScatterMode mode,
                 int fill, float value, const Kernel& how);

// The element offsets of rows of k indices (offsets.h): indices is the contiguous [rows, k], sizes and
// strides have k entries. Returns the i64 offsets [rows].
Tensor gpu_offsets(const char* op, const Tensor& indices, const std::vector<int64_t>& sizes, const std::vector<int64_t>& strides,
                   int64_t per_batch, int64_t batch_stride, bool wrap, const Kernel& how);

// The elements the contiguous bool mask [n] selects, in order (compact.h): `positions` is the i64 running
// count of the mask. op 0 writes x's elements (x contiguous [n]), 1 their positions, 2 their indices over
// `shape` as rows of out [count, rank].
void gpu_compact(int op, const Tensor& out, const Tensor& mask, const Tensor& positions, const Tensor& x, const Shape& shape,
                 const Kernel& how);

// ---- sorting ----

// Sorts the lines along axis of the contiguous x into values and indices (i64), x's shape (as cpu_sort).
void gpu_sort(const Tensor& values, const Tensor& indices, const Tensor& x, int axis, bool descending, const Kernel& how);
// Where each value goes in its row of sorted (as cpu_search); sorted and values contiguous.
// Convolution (kernels/conv.h) of the contiguous f32 x [N, C, H, W] and weight [O, C / groups, kh, kw] into a
// new [N, O, Ho, Wo] (bias [O] contiguous or null): gpu_conv2d a thread per output (few taps per output),
// gpu_conv2d_tiled an implicit gemm over 64 × 128 output tiles (many taps). gpu_conv_transpose2d is the
// transposed convolution of weight [C, O / groups, kh, kw] into [N, O, Ho, Wo], as an implicit gemm per
// stride phase; s's padding is the transposed convolution's, and Ho and Wo include its output padding.
struct ConvShape {
    int64_t kh, kw, sh, sw, ph, pw, dh, dw, groups, ho, wo;
};
Tensor gpu_conv2d(const Tensor& x, const Tensor& weight, const Tensor* bias, const ConvShape& s, Device device);
Tensor gpu_conv2d_tiled(const Tensor& x, const Tensor& weight, const Tensor* bias, const ConvShape& s, Device device);
Tensor gpu_conv_transpose2d(const Tensor& x, const Tensor& weight, const Tensor* bias, const ConvShape& s, Device device);

// Pooling and resizing of the contiguous f32 x [N, C, H, W] into a new [N, C, ho, wo] (kernels/pool.h):
// op 0 max, 1 average, 2 max with *indices (i64, ih·W + iw), 3 nearest, 4 bilinear; include_pad is the
// average's count_include_pad, or bilinear's align_corners.
struct PoolShape {
    int64_t kh = 1, kw = 1, sh = 1, sw = 1, ph = 0, pw = 0, ho, wo;
    bool include_pad = false;
};
Tensor gpu_pool(int op, const Tensor& x, const PoolShape& s, Device device, Tensor* indices = nullptr);

// tril (upper false) or triu of the contiguous f32 x [..., rows, columns] into a new tensor (kernels/triangle.h).
Tensor gpu_triangle(const Tensor& x, int64_t diagonal, bool upper, Device device);
// Whether device has matrix multiply units our kernels use (an Apple7 or later Metal GPU): gpu_gemm and
// gpu_attention run only there.
bool gpu_matrix_units(Device device);
// softmax(scale · q kᵀ) v in one kernel (kernels/attention.h): q [batch, l, d], k [batch, s, d], v [batch, s, dv],
// all contiguous, d and dv at most 64; causal hides key j from query i when j > i + s - l. Only where
// gpu_matrix_units.
Tensor gpu_attention(const Tensor& q, const Tensor& k, const Tensor& v, bool causal, float scale, const Kernel& how);

// out [segments, D] = the sums of the row ranges [bounds[s], bounds[s + 1]) of the contiguous f32 data
// [N, D] (D: the product of data's other axes); bounds i64 [segments + 1], contiguous.
Tensor gpu_segment_sum(const Tensor& data, const Tensor& bounds, int64_t segments, const Kernel& how);
void gpu_search(const Tensor& out, const Tensor& sorted, const Tensor& values, bool right, const Kernel& how);

} // namespace mensurflow
