// Data movement: joining, cutting, padding, tiling and reordering tensors, the gradients of gather
// and index_select, and sum_to_shape. The last argument says where an op runs (see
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

} // namespace mensurflow
