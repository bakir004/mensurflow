// BLAS level 2, and the batched GEMM: gemm calls underneath (cuBLAS, MPS, our Vulkan kernel, the CPU's), so
// they take the gemm's kernel parameters. The controllers are src/ops/blas/level2.cpp.
#pragma once

#include <mensurflow/blas/gemm.hpp>
#include <mensurflow/tensor.hpp>

namespace mensurflow {

// alpha·op(A)·x + beta·y as a new [m] vector: op(A) is A [m, n] or, with trans_a, Aᵀ; x is [n]; y (optional)
// is [m]. what.trans_b is ignored.
Tensor gemv(const Tensor& a, const Tensor& x, const Tensor* y = nullptr, GemmParams what = {}, GemmKernel how = {});
Tensor matvec(const Tensor& a, const Tensor& x, GemmKernel how = {}); // A·x

// A + alpha·x·yᵀ, the rank-1 update, as a new [m, n] tensor (A is not changed). x is [m], y is [n].
Tensor ger(float alpha, const Tensor& x, const Tensor& y, const Tensor& a, GemmKernel how = {});

// One gemm per batch entry: alpha·op(A[i])·op(B[i]) + beta·C[i] for A [batch, ...], B [batch, ...] and C
// (optional) [batch, m, n], as a new [batch, m, n] tensor.
Tensor gemm_strided_batched(const Tensor& a, const Tensor& b, const Tensor* c = nullptr, GemmParams what = {},
                            GemmKernel how = {});

} // namespace mensurflow
