// Data movement: joining, cutting, padding, tiling and reordering tensors, the gradients of gather
// and index_select, sum_to_shape, moving blocks between depth, space and batch, reversing
// variable-length sequences, and reinterpreting bits. The last argument says where an op runs (see
// execution.hpp); the result is on the inputs' device.
#pragma once

#include "mensurflow/execution.hpp"
#include "mensurflow/tensor.hpp"

#include <cstdint>
#include <vector>

namespace mensurflow {

// Joins tensors along `axis` (negative counts from the end) into a new contiguous tensor, like
// torch.cat. All inputs need the same rank, dtype and device, and the same size in every dimension
// except `axis`; inputs that are empty along `axis` are allowed. Views are accepted. Only float32,
// and only on the CPU so far. Not differentiable yet.
// Throws invalid_argument for an empty list, an undefined tensor, a 0-d tensor, an axis out of
// range, or mismatched ranks, sizes, dtypes or devices.
Tensor concat(const std::vector<Tensor>& tensors, int axis = 0,
              Execution execution = Execution::Auto);

// Cuts x along `axis` into pieces of `size` elements (the last piece may be smaller), like
// torch.split. The pieces are views that share x's memory: nothing is copied, so this costs the
// same at any size; call contiguous() on a piece that needs its own packed memory.
// Throws invalid_argument for a 0-d tensor, an axis out of range, or a size below 1.
std::vector<Tensor> split(const Tensor& x, std::int64_t size, int axis = 0);

// The same with one size per piece; the sizes must be non-negative and add up to x's size along
// `axis`. Throws invalid_argument otherwise.
std::vector<Tensor> split(const Tensor& x, const std::vector<std::int64_t>& sizes, int axis = 0);

// Constant padding, like torch.nn.functional.pad in "constant" mode: `padding` lists
// (before, after) pairs starting from the LAST dimension, so {1, 2} pads the last dimension with 1
// element before and 2 after, and {1, 2, 3, 4} also pads the dimension before it with 3 and 4. It
// may cover fewer dimensions than x has. The new elements are `value`; the result is a new
// contiguous tensor. Only float32, and only on the CPU so far. Records autograd for x.
// Throws invalid_argument for an odd-length or too long padding list, a negative amount (cropping
// is not supported), or an undefined tensor.
Tensor pad(const Tensor& x, const std::vector<std::int64_t>& padding, float value = 0.0f,
           Execution execution = Execution::Auto);

// How pad fills the new elements.
//   Constant   `value` (the overload above).
//   Reflect    the input mirrored at its edge, without repeating the edge element:
//              [1, 2, 3] padded by 2 on both sides is [3, 2, 1, 2, 3, 2, 1]. Each amount must be
//              smaller than the size of its dimension.
//   Replicate  the edge element repeated: [1, 2, 3] -> [1, 1, 1, 2, 3, 3, 3]. A padded dimension
//              must not be empty.
// As torch.nn.functional.pad in the same modes, but any dimension may be padded (torch pads only
// the last one to three in these modes). Records autograd for x in every mode: the gradient of a
// padded element goes back to the input element it copies, and copies of one element add up.
enum class PadMode { Constant, Reflect, Replicate };

Tensor pad(const Tensor& x, const std::vector<std::int64_t>& padding, PadMode mode,
           float value = 0.0f, Execution execution = Execution::Auto);

// Select elements along `axis` using an I64 index tensor. `gather` requires indices to have the
// same rank as x; non-axis dimensions must not exceed x. Indices must be in [0, x.size(axis)).
Tensor gather(const Tensor& x, const Tensor& indices, int axis = 0,
              Execution execution = Execution::Auto);

// Select complete slices along `axis` using a one-dimensional I64 index tensor.
Tensor index_select(const Tensor& x, const Tensor& indices, int axis = 0,
                    Execution execution = Execution::Auto);

// gather and index_select record autograd for x; their backward passes are these two functions,
// also callable directly. Both return a new float32 tensor of `input_shape` that is zero except
// where the forward op read: there the gradient elements that came from that position are added,
// in index order, so repeated indices accumulate and the bits do not depend on the thread count.

// gradient has the shape of indices (the gather output); indices and axis as in gather.
Tensor gather_backward(const Tensor& gradient, const Tensor& indices, const Shape& input_shape,
                       int axis = 0, Execution execution = Execution::Auto);

// gradient has input_shape with the axis replaced by indices.size(0); indices as in index_select.
Tensor index_select_backward(const Tensor& gradient, const Tensor& indices,
                             const Shape& input_shape, int axis = 0,
                             Execution execution = Execution::Auto);

// The sum of x over its broadcast dimensions, down to `shape`: the reverse of expand, used to bring
// a gradient back to the shape of an input that was broadcast. `shape` aligns with x from the right
// (it may have fewer dimensions; the missing leading ones are summed away), and each of its sizes
// equals the size of x or is 1 (summed over). Sums are taken in double over blocks fixed by the
// shape, so the result is the same at every thread count. Returns a new contiguous tensor (a copy
// when the shapes are equal). Records autograd for x (its backward is expand). Float32, CPU.
Tensor sum_to_shape(const Tensor& x, const Shape& shape, Execution execution = Execution::Auto);

// Joins tensors of one shape along a new dimension at `axis` (0 .. rank, negative counts from the
// end of the result), like torch.stack: n tensors of [A, B] stacked at axis 1 give [A, n, B]. The
// same rules as concat (one dtype and device, views accepted, float32 CPU); records autograd for
// every input that requires it.
Tensor stack(const std::vector<Tensor>& tensors, int axis = 0,
             Execution execution = Execution::Auto);

// The slices of x along `axis`, as views without that dimension (x.select(axis, i) for every i),
// like torch.unbind. Nothing is copied.
std::vector<Tensor> unstack(const Tensor& x, int axis = 0);

// Tiles x: dimension d of the result is repeats[d] copies of dimension d of x, one after another,
// like torch.Tensor.repeat. repeats may be longer than the rank of x (x is then treated as having
// leading dimensions of size 1) but not shorter; a repeat of 0 gives an empty dimension. Records
// autograd (the gradient sums over the copies).
Tensor repeat(const Tensor& x, const std::vector<std::int64_t>& repeats,
              Execution execution = Execution::Auto);

// Reverses the order of the elements along each of `dims` (negative counts from the end; no
// dimension twice), like torch.flip. Records autograd.
Tensor flip(const Tensor& x, const std::vector<int>& dims, Execution execution = Execution::Auto);

// Shifts the elements along each of `dims` by the matching entry of `shifts`, wrapping around at
// the end (element i moves to (i + shift) mod size; a negative shift moves the other way), like
// torch.roll. With `dims` empty, x is rolled as if flattened and `shifts` has one entry. A
// dimension listed twice is shifted by the sum. Records autograd.
Tensor roll(const Tensor& x, const std::vector<std::int64_t>& shifts,
            const std::vector<int>& dims = {}, Execution execution = Execution::Auto);

// The lower (tril) or upper (triu) triangle of the matrices in the last two dimensions of x (rank
// at least 2); the other elements become 0. tril keeps x[i][j] with j <= i + diagonal and triu
// keeps j >= i + diagonal, so diagonal = 0 is the main diagonal, > 0 above it and < 0 below, like
// torch.tril / torch.triu. Records autograd.
Tensor tril(const Tensor& x, std::int64_t diagonal = 0, Execution execution = Execution::Auto);
Tensor triu(const Tensor& x, std::int64_t diagonal = 0, Execution execution = Execution::Auto);

// ---- 2026-12-01 plan: blocks between depth, space and batch; sequences; bits -------------------
// Every op below returns a new contiguous tensor (views are accepted as inputs), runs float32 on
// the CPU (bitcast: any dtype), gives the same bits at every thread count (they are copies), and,
// except bitcast, records autograd for x: each is a permutation of elements, so its gradient is the
// inverse op applied to the output gradient.

// The order of the b * b channels that make one output channel of depth_to_space.
//   DCR  input channel (p * b + q) * C + k holds block position (p, q) of output channel k:
//        ONNX DepthToSpace's default and TensorFlow's depth_to_space.
//   CRD  input channel k * b * b + p * b + q: torch.nn.functional.pixel_shuffle (ONNX mode "CRD").
enum class DepthToSpaceMode { DCR, CRD };

// NCHW [N, C * b * b, H, W] -> [N, C, H * b, W * b]: out[n, k, i * b + p, j * b + q] is the input
// channel of (k, p, q) at (i, j) (see DepthToSpaceMode). The channel count must be a multiple of
// b * b; block_size >= 1. Super-resolution heads (pixel shuffle).
Tensor depth_to_space(const Tensor& x, std::int64_t block_size,
                      DepthToSpaceMode mode = DepthToSpaceMode::DCR,
                      Execution execution = Execution::Auto);

// The inverse: [N, C, H * b, W * b] -> [N, C * b * b, H, W], each b x b block of a channel moved
// into b * b channels in the same order (CRD is torch.nn.functional.pixel_unshuffle). H and W must
// be multiples of b.
Tensor space_to_depth(const Tensor& x, std::int64_t block_size,
                      DepthToSpaceMode mode = DepthToSpaceMode::DCR,
                      Execution execution = Execution::Auto);

// TensorFlow's space_to_batch_nd on the m = block_shape.size() dimensions that start at
// `spatial_axis` (1, the TensorFlow / NHWC layout, by default; 2 for NCHW). Dimension 0 is the
// batch B; the dimensions between it and spatial_axis and those after the blocked ones are carried
// along. Each blocked dimension of size S is padded with zeros by (before, after) from `paddings`
// (pairs in dimension order, all zeros when empty; S + before + after must be a multiple of the
// block size b) and cut into blocks of b: the result has batch prod(block_shape) * B and size
// (S + before + after) / b in that dimension, and batch entry o * B + s holds block offset o
// (row-major over the m offsets) of sample s. Dilated convolution as an ordinary one: space_to_batch,
// conv2d, batch_to_space.
Tensor space_to_batch(const Tensor& x, const std::vector<std::int64_t>& block_shape,
                      const std::vector<std::int64_t>& paddings = {}, int spatial_axis = 1,
                      Execution execution = Execution::Auto);

// The inverse (TensorFlow's batch_to_space_nd): the batch, a multiple of prod(block_shape), is
// folded back into the blocked dimensions (size T becomes T * b), then (before, after) elements are
// cropped from each of them (`crops` in dimension order, all zeros when empty; before + after <=
// T * b). batch_to_space(space_to_batch(x, block, pads), block, pads) is x.
Tensor batch_to_space(const Tensor& x, const std::vector<std::int64_t>& block_shape,
                      const std::vector<std::int64_t>& crops = {}, int spatial_axis = 1,
                      Execution execution = Execution::Auto);

// Reverses the first lengths[i] elements along seq_axis of every entry i of batch_axis and copies
// the rest, like ONNX ReverseSequence and tf.reverse_sequence (the defaults are ONNX's [T, B, ...]
// layout). lengths is a 1-D I64 tensor with one entry per batch entry, each in [0, sequence
// length]; the two axes must differ. A bidirectional RNN reads the padded batch backwards with it.
Tensor reverse_sequence(const Tensor& x, const Tensor& lengths, int seq_axis = 0,
                        int batch_axis = 1, Execution execution = Execution::Auto);

// The bytes of x read as `dtype`, which must have the same size as x's dtype (F32 <-> I32,
// F16 <-> BF16, I64, U8; Bool -> U8, but not other dtypes -> Bool, whose bytes must be 0 or 1), like
// tf.bitcast or torch.Tensor.view(dtype), but a new tensor: no value is converted, so -0.0f becomes
// the I32 0x80000000 and a NaN keeps its payload. Not differentiable. Unlike cast, which converts
// values.
Tensor bitcast(const Tensor& x, DType dtype, Execution execution = Execution::Auto);

} // namespace mensurflow
