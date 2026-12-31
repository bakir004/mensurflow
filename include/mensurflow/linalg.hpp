// einsum and pairwise distances, built on the batched GEMM (every device). The controllers are
// src/ops/linalg/.
#pragma once

#include <mensurflow/blas/gemm.hpp>
#include <mensurflow/tensor.hpp>

#include <string>
#include <vector>

namespace mensurflow {

// Einstein summation, as numpy.einsum without "...": "ij,jk->ik" (a matmul), "bij,bjk->bik", "ii->i" (a
// diagonal), "ij->" (a sum). Without "->" the output has the indices that appear once, in alphabetical
// order. Two operands become one batched gemm; more are contracted left to right.
Tensor einsum(const std::string& equation, const std::vector<Tensor>& operands, GemmKernel how = {});

// |x_i - y_j|^2 for x [N, D] and y [M, D], as [N, M]: |x|^2 + |y|^2 - 2 x yᵀ, clamped at 0.
Tensor pairwise_squared_distances(const Tensor& x, const Tensor& y, GemmKernel how = {});

} // namespace mensurflow
