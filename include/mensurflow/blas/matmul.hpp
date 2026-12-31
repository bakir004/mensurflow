// matmul: A·B. Its controller is src/ops/blas/matmul.cpp. It has no kernels of its own: it runs gemm's.
#pragma once

#include <mensurflow/blas/gemm.hpp>

namespace mensurflow {

// The same kernel as gemm, so the same parameters, and the same tuning entries.
using MatmulKernel = GemmKernel;

// A·B for matrices A [m, k] and B [k, n]; the result is [m, n]. gemm with alpha = 1, beta = 0, no transposes.
Tensor matmul(const Tensor& a, const Tensor& b, MatmulKernel how = {});
Device matmul_device(int64_t m, int64_t n, int64_t k); // gemm_device() for a [m, k]·[k, n] matmul

} // namespace mensurflow
