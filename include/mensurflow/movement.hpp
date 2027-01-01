// Moving elements around: views (no values copied) and the copies built from them. The controllers are
// src/ops/movement/.
//
// Views share x's storage and cost the same at any size; they work for every dtype and on every device.
// The copies return a new contiguous tensor on x's device. Most are views plus copies into slices of the
// output, so they run on every device; the ones that read index tensors (gather, index_select,
// reverse_sequence) use the GPU's gather kernel there. Axes may be negative (counted from the end).
#pragma once

#include <mensurflow/device.hpp>
#include <mensurflow/kernel.hpp>
#include <mensurflow/tensor.hpp>

#include <cstdint>
#include <vector>

namespace mensurflow {

// ---- views ----

// The same values in a new shape with as many elements; one size may be -1 (inferred). A view when x's
// strides allow it (always for a contiguous x), else a contiguous copy on x's device first.
Tensor reshape(const Tensor& x, Shape shape);
// The same, but never a copy: throws when x's strides cannot read the new shape (a transposed x, say).
Tensor view(const Tensor& x, Shape shape);
Tensor flatten(const Tensor& x, int start_axis = 0, int end_axis = -1); // those axes merged into one
Tensor permute(const Tensor& x, const std::vector<int>& order);          // axis i of the result is order[i] of x
Tensor squeeze(const Tensor& x, int axis);                              // drops axis, which must have size 1
Tensor squeeze(const Tensor& x);                                        // drops every axis of size 1
Tensor unsqueeze(const Tensor& x, int axis);                            // a new axis of size 1 at axis (-1: last)
Tensor broadcast_to(const Tensor& x, const Shape& shape);               // sizes of 1 repeated, with stride 0
Tensor expand(const Tensor& x, const Shape& shape);                     // PyTorch's name for broadcast_to
// Any shape and strides (in elements, >= 0) over x's storage, from element `offset` of it (-1: where x
// starts), as torch.as_strided. Elements may repeat (stride 0, overlapping windows); every element the view
// reaches must be inside the storage.
Tensor as_strided(const Tensor& x, Shape shape, Strides strides, int64_t offset = -1);
// Elements start, start + step, ... before end along axis. start and end may be negative (from the end)
// and are clamped to the axis, as in Python; step >= 1.
Tensor slice(const Tensor& x, int axis, int64_t start, int64_t end, int64_t step = 1);
Tensor select(const Tensor& x, int axis, int64_t index);                      // removes axis; index may be negative
Tensor diagonal(const Tensor& x, int64_t offset = 0, int axis0 = 0, int axis1 = 1); // as the last axis
std::vector<Tensor> split(const Tensor& x, int64_t size, int axis = 0);       // pieces of size (the last smaller)
std::vector<Tensor> split(const Tensor& x, const std::vector<int64_t>& sizes, int axis = 0);
std::vector<Tensor> unstack(const Tensor& x, int axis = 0); // select() of every index
// The same bytes read as another dtype of the same size (f32 <-> i32).
Tensor bitcast(const Tensor& x, DType dtype);

// x itself when it is contiguous, else a contiguous copy on x's device (a GPU copy for a GPU tensor).
Tensor contiguous(const Tensor& x, Kernel how = {});

// ---- copies ----

// Joins tensors along axis; same rank, dtype and device, and the same sizes except along axis.
Tensor concat(const std::vector<Tensor>& tensors, int axis = 0, Kernel how = {});
// Joins tensors of one shape along a new axis.
Tensor stack(const std::vector<Tensor>& tensors, int axis = 0, Kernel how = {});

// Padding, as torch.nn.functional.pad: (before, after) pairs from the LAST axis backwards, so {1, 2} pads
// the last axis with 1 before and 2 after. Constant: the new elements are `value`. Reflect: mirrored
// without the edge ([1, 2, 3] by 2: [3, 2, 1, 2, 3, 2, 1]; padding < size). Replicate: the edge repeated.
enum class PadMode { constant, reflect, replicate };
Tensor pad(const Tensor& x, const std::vector<int64_t>& padding, PadMode mode = PadMode::constant, float value = 0,
           Kernel how = {});

// Axis d of the result is repeats[d] copies of axis d of x (torch.Tensor.repeat); repeats may be longer
// than x's rank (leading axes of size 1).
Tensor repeat(const Tensor& x, const std::vector<int64_t>& repeats, Kernel how = {});
Tensor flip(const Tensor& x, const std::vector<int>& axes, Kernel how = {});
// Element i moves to (i + shift) mod size along each axis; with axes empty, x is rolled as if flat.
Tensor roll(const Tensor& x, const std::vector<int64_t>& shifts, const std::vector<int>& axes = {}, Kernel how = {});

// The lower (tril) or upper (triu) triangle of the matrices in the last two axes: tril keeps j <= i +
// diagonal, triu j >= i + diagonal; the rest is 0.
Tensor tril(const Tensor& x, int64_t diagonal = 0, Kernel how = {});
Tensor triu(const Tensor& x, int64_t diagonal = 0, Kernel how = {});

// Picking by index tensors (i32 or i64, in [0, size) or negative from the end).
// gather: out[i][j][k] = x[i][indices[i][j][k]][k] for axis 1 (torch.gather); indices has x's rank.
Tensor gather(const Tensor& x, const Tensor& indices, int axis = 0, Kernel how = {});
// The whole slices of x at `indices` (1-d) along axis.
Tensor index_select(const Tensor& x, const Tensor& indices, int axis = 0, Kernel how = {});
// Reverses the first lengths[b] elements along seq_axis of each entry b of batch_axis (ONNX ReverseSequence).
Tensor reverse_sequence(const Tensor& x, const Tensor& lengths, int seq_axis = 0, int batch_axis = 1, Kernel how = {});

// Blocks between depth and space (NCHW). DCR: input channel (p * b + q) * C + k holds block position (p, q)
// of output channel k (ONNX's default, TensorFlow); CRD: channel k * b * b + p * b + q (torch's pixel_shuffle).
enum class DepthToSpaceMode { dcr, crd };
Tensor depth_to_space(const Tensor& x, int64_t block, DepthToSpaceMode mode = DepthToSpaceMode::dcr, Kernel how = {});
Tensor space_to_depth(const Tensor& x, int64_t block, DepthToSpaceMode mode = DepthToSpaceMode::dcr, Kernel how = {});
// TensorFlow's space_to_batch_nd and batch_to_space_nd on the block_shape.size() axes from spatial_axis:
// each padded by its (before, after) pair of `paddings` (all 0 when empty) and cut into blocks, which go to
// the batch: batch entry o * B + s holds block offset o (row-major) of sample s. batch_to_space undoes it,
// cropping `crops`.
Tensor space_to_batch(const Tensor& x, const std::vector<int64_t>& block_shape, const std::vector<int64_t>& paddings = {},
                      int spatial_axis = 1, Kernel how = {});
Tensor batch_to_space(const Tensor& x, const std::vector<int64_t>& block_shape, const std::vector<int64_t>& crops = {},
                      int spatial_axis = 1, Kernel how = {});

} // namespace mensurflow
