// einsum and pairwise distances, composed from the GEMM and the reductions. The last argument says
// where the op runs (see execution.hpp). Only float32, and only CPU kernels so far.
#pragma once

#include "mensurflow/execution.hpp"
#include "mensurflow/tensor.hpp"

#include <string>
#include <vector>

namespace mensurflow {

// Einstein summation, e.g. einsum("bij,bjk->bik", {a, b}) (batched matmul), "ij->ji" (transpose),
// "ij->" (sum), "i,j->ij" (outer product), "bhqd,bhkd->bhqk" (attention scores).
//
// The equation has one comma-separated term of letters per operand, each letter naming one
// dimension, and optionally "->" and the output term. Without "->" the output is every letter that
// appears exactly once, in alphabetical order (NumPy's rule). A letter's dimensions must have equal
// sizes (no broadcasting of size 1). Letters missing from the output are summed.
//
// Lowering: a letter found in only one operand and not in the output is summed first (sum along
// the axis); then each pair of operands, left to right, becomes one gemm_strided_batched call:
// letters in both operands and the output are the batch, letters in both but not the output are
// contracted (K), the others are M and N; the operands are permuted to [batch, M, K] and
// [batch, K, N] (a copy when the permutation is not the identity) and the result is permuted to the
// output's order.
//
// Not supported (invalid_argument): "..." (ellipsis), a letter repeated within one term (a
// diagonal), a letter repeated in the output, an output letter found in no operand.
//
// Records autograd for every operand: the gradient of operand i is itself an einsum of the output
// gradient with the other operands, broadcast over the letters only operand i has.
Tensor einsum(const std::string& equation, const std::vector<Tensor>& operands,
              Execution execution = Execution::Auto);

// Squared Euclidean distances between the rows of x [n, d] and y [m, d] (or a batch,
// [b, n, d] and [b, m, d]): out[i, j] = |x_i - y_j|^2, shape [n, m] ([b, n, m]). Computed as
// |x_i|^2 + |y_j|^2 - 2 x_i . y_j: one GEMM writes -2 x y^T, then one pass adds the squared norms
// and clamps at 0, since the cancellation can leave small negative values when x_i is close to
// y_j. Records autograd for x and y (zero where the clamp was active).
Tensor pairwise_squared_distances(const Tensor& x, const Tensor& y,
                                  Execution execution = Execution::Auto);

} // namespace mensurflow
