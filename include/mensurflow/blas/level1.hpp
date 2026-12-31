// BLAS level 1 beyond dot (blas/dot.hpp): elementwise and reduction kernels underneath, so every device runs
// them. copy and axpy are in elementwise.hpp. Its controller is src/ops/blas/level1.cpp.
#pragma once

#include <mensurflow/kernel.hpp>
#include <mensurflow/tensor.hpp>

namespace mensurflow {

Tensor scal(float alpha, const Tensor& x, Kernel how = {});                   // alpha·x
Tensor asum(const Tensor& x, Kernel how = {});                                // sum |x|, a 0-d tensor
Tensor nrm2(const Tensor& x, Kernel how = {});                                // sqrt(sum x^2), a 0-d tensor

} // namespace mensurflow
