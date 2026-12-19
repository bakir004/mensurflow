// Integer labels, index and position tensors, trainable lookup tables, writes into parts of a
// tensor (scatter, index_put, the *_scatter ops), boolean-mask selection and nonzero. The result
// stays on the inputs' device; CPU kernels are available so far, following the same execution
// policy as the other public ops.
//
// Index tensors are I64 and every index must lie in [0, size) of the dimension it addresses
// (negative indices are rejected, as in gather). Values are float32. Every op returns a new
// contiguous tensor; inputs are never modified. Where several writes reach one element they are
// applied in a defined order (index order, row-major), so results never depend on the thread count.
//
// Ops whose output size depends on the data (masked_select, nonzero) run in two passes: the first
// counts the selected elements in fixed blocks, the host reads the count and allocates exactly that
// output, and the second pass writes each block from its prefix-sum offset. Nothing is allocated
// for the worst case, and the count is synchronous (on a GPU it would be one read back).
#pragma once

#include "mensurflow/execution.hpp"
#include "mensurflow/tensor.hpp"

#include <cstdint>
#include <limits>
#include <vector>

namespace mensurflow {

// Appends a dimension of `num_classes` to an I64 index tensor. The output is I64, with one at
// each selected class and zero elsewhere. Indices may be scalar, empty or strided; classes must
// be positive and every index must be in [0, num_classes). This integer op is not differentiable.
Tensor one_hot(const Tensor& indices, std::int64_t num_classes,
               Execution execution = Execution::Auto);

// Looks up rows of a float32 [num_embeddings, embedding_dim] table with I64 indices of any rank.
// The output shape is indices.shape() + [embedding_dim]. Views are accepted; negative and
// out-of-range indices are errors. Autograd accumulates gradients only into the weight table.
Tensor embedding(const Tensor& weight, const Tensor& indices,
                 Execution execution = Execution::Auto);

// Backward of embedding: gradient.shape() must be indices.shape() + [embedding_dim]. Returns
// float32 [num_embeddings, embedding_dim], summing gradients for repeated indices in input order.
// All indices must be in [0, num_embeddings); unused rows receive zero. Not differentiable itself.
Tensor embedding_backward(const Tensor& gradient, const Tensor& indices,
                          std::int64_t num_embeddings, Execution execution = Execution::Auto);

// Evenly spaced values start, start + step, ... below end (above it for a negative step), like
// torch.arange: ceil((end - start) / step) elements, each computed as start + i * step in double
// and rounded once. dtype F32 or I64 (I64 needs integral start, end and step). step must be nonzero
// and point from start towards end (end == start gives an empty tensor). Not differentiable.
Tensor arange(double start, double end, double step = 1.0, DType dtype = DType::F32,
              Execution execution = Execution::Auto);
// [0, 1, ..., end - 1].
Tensor arange(double end, DType dtype = DType::F32, Execution execution = Execution::Auto);

// scatter(x, axis, index, src): a copy of x in which, for every position p of index (row-major),
// the element at p with its `axis` coordinate replaced by index[p] is set to src[p], like
// torch.scatter. index has the rank of x, index.size(d) <= src.size(d) for every d and
// <= x.size(d) for d != axis; only the first index.size(d) elements of src are read. When two
// positions write one element, the later one (row-major) wins. Records autograd for x (zero where
// written) and src (the gradient gathered at index).
Tensor scatter(const Tensor& x, int axis, const Tensor& index, const Tensor& src,
               Execution execution = Execution::Auto);
// The same with every written element set to `value`.
Tensor scatter(const Tensor& x, int axis, const Tensor& index, float value,
               Execution execution = Execution::Auto);

// How scatter_reduce combines the elements written to one place: their sum, product, mean, or
// largest / smallest value (a NaN propagates).
enum class ScatterReduction { Sum, Prod, Mean, Amax, Amin };

// scatter, with the written elements combined by `reduce` instead of overwritten, like
// torch.scatter_reduce. include_self = true lets the element of x take part (the mean then counts
// it); false starts each written element from the source values alone (elements nothing is written
// to keep x either way). Contributions are combined in row-major order of index. Records autograd
// for x and src for Sum, Mean, Amax and Amin (Amax / Amin split the gradient evenly between all the
// contributions equal to the result, as torch does); Prod is not differentiable and throws
// invalid_argument when a gradient would be needed.
Tensor scatter_reduce(const Tensor& x, int axis, const Tensor& index, const Tensor& src,
                      ScatterReduction reduce, bool include_self = true,
                      Execution execution = Execution::Auto);

// index_put(x, indices, values): a copy of x with x[indices[0][b], ..., indices[k-1][b], ...] set
// to values[b, ...] for every position b of the broadcast index tensors, like torch.index_put
// (x[idx0, idx1] = values in Python). indices holds 1 <= k <= x.dim() I64 tensors that broadcast
// together to a shape B; they address the first k dimensions of x, and values broadcasts to
// B + the remaining dimensions of x. With accumulate the values are added instead (repeated targets
// all add up, in row-major order of B); without it the last write to a target wins. Records
// autograd for x and values.
Tensor index_put(const Tensor& x, const std::vector<Tensor>& indices, const Tensor& values,
                 bool accumulate = false, Execution execution = Execution::Auto);

// slice_scatter(x, src, axis, start, end, step): a copy of x with src written into
// x.slice(axis, start, end, step) (the same Python-style bounds); src has the shape of that slice,
// like torch.slice_scatter. Records autograd for x and src.
Tensor slice_scatter(const Tensor& x, const Tensor& src, int axis = 0, std::int64_t start = 0,
                     std::int64_t end = std::numeric_limits<std::int64_t>::max(),
                     std::int64_t step = 1, Execution execution = Execution::Auto);

// select_scatter(x, src, axis, index): a copy of x with src written into x.select(axis, index); src
// has the shape of x without `axis`, like torch.select_scatter (a KV-cache row update). Records
// autograd for x and src.
Tensor select_scatter(const Tensor& x, const Tensor& src, int axis, std::int64_t index,
                      Execution execution = Execution::Auto);

// diagonal_scatter(x, src, offset, d0, d1): a copy of x with src written into
// x.diagonal(offset, d0, d1), like torch.diagonal_scatter; overwrites a diagonal, and builds a
// diagonal matrix from a vector v as diagonal_scatter(zeros({n, n}), v). Records autograd.
Tensor diagonal_scatter(const Tensor& x, const Tensor& src, std::int64_t offset = 0, int d0 = 0,
                        int d1 = 1, Execution execution = Execution::Auto);

// The elements of x where the Bool mask is true, in row-major order, as a 1-D tensor (ONNX
// Compress), like torch.masked_select. x and mask broadcast together. The output size is the
// number of true elements (see the two-pass rule above). Records autograd for x.
Tensor masked_select(const Tensor& x, const Tensor& mask, Execution execution = Execution::Auto);

// A copy of x in which the elements where the Bool mask (same shape as x, or broadcastable to it)
// is true are replaced, in row-major order, by consecutive elements of source, like
// torch.masked_scatter. source needs at least as many elements as the mask has true values; its
// shape does not matter and the rest of it is ignored. Records autograd for x and source.
Tensor masked_scatter(const Tensor& x, const Tensor& mask, const Tensor& source,
                      Execution execution = Execution::Auto);

// The coordinates of the nonzero elements of x (float32: not equal to 0, so NaN counts and -0 does
// not; Bool: true) in row-major order, as an I64 tensor [count, x.dim()], like torch.nonzero. The
// count is found by the counting pass first. Not differentiable.
Tensor nonzero(const Tensor& x, Execution execution = Execution::Auto);

// ---- 2026-12-01 plan: index tuples and unique ---------------------------------------------------

// gather_nd(x, indices, batch_dims): the slices of x addressed by index tuples, like ONNX GatherND
// and tf.gather_nd. The last dimension of the I64 `indices` holds tuples of k <= x.dim() -
// batch_dims indices, each addressing dimensions batch_dims .. batch_dims + k - 1 of x; the result
// is indices.shape()[:-1] + x.shape()[batch_dims + k:], each tuple replaced by the slice it picks.
// The first batch_dims dimensions of indices and x must be equal: tuple b of batch entry s indexes
// into x[s]. Records autograd for x (the gradient adds up at repeated tuples, in row-major order).
Tensor gather_nd(const Tensor& x, const Tensor& indices, int batch_dims = 0,
                 Execution execution = Execution::Auto);

// scatter_nd(x, indices, updates): a copy of x with the slice at each index tuple (as in gather_nd,
// without batch dimensions) replaced by the matching slice of updates, like ONNX ScatterND and
// tf.tensor_scatter_nd_update; with accumulate added to it instead (tf.tensor_scatter_nd_add).
// updates.shape() must be indices.shape()[:-1] + x.shape()[k:]. Repeated tuples: the last write
// wins, or all add up in row-major order (index_put's rule; it shares index_put's kernel). Records
// autograd for x and updates.
Tensor scatter_nd(const Tensor& x, const Tensor& indices, const Tensor& updates,
                  bool accumulate = false, Execution execution = Execution::Auto);

// tf.scatter_nd: zeros of `shape` with the updates added at the index tuples (repeated tuples add
// up). Records autograd for updates.
Tensor scatter_nd(const Tensor& indices, const Tensor& updates, const Shape& shape,
                  Execution execution = Execution::Auto);

// The result of unique: the distinct values in ascending order (1-D float32), for every element of
// x the position of its value in `values` (I64, x's shape), and how often each value occurs (I64).
struct UniqueResult {
    Tensor values;
    Tensor inverse;
    Tensor counts;
};

// The distinct values of float32 x (flattened), sorted, with inverse indices and counts, like
// torch.unique(x, sorted=True, return_inverse=True, return_counts=True). -0 and +0 are one value
// (the first in input order keeps its bits); every NaN is a value of its own (NaN != NaN), after all
// numbers. The output size depends on the data: x is sorted (sort), a counting pass finds the
// distinct values per fixed block, the host allocates exactly that many, and the writing pass
// fills each block from its offset (the dynamic-size rule above). The same result at every thread
// count. Not differentiable.
UniqueResult unique(const Tensor& x, Execution execution = Execution::Auto);

// One-hot of the argmax along `axis` (ONNX Hardmax): float32 of the shape of x, 1 at the largest
// element of each line along the axis and 0 elsewhere. Ties choose the first position, and a NaN
// beats every number (the first NaN is chosen), as in argmax. The axis must not be empty. Not
// differentiable (its gradient is zero wherever it is defined).
Tensor hardmax(const Tensor& x, int axis = -1, Execution execution = Execution::Auto);

} // namespace mensurflow
