// BLAS level 1 on CUDA through cuBLAS: dot, scal, asum, nrm2 and copy (level1.cpp).
#pragma once
#include "core/dispatcher.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <vector>

namespace mensurflow::detail {
// Each queues its work on `stream` and returns the device workspace it allocated (packed copies of
// views cuBLAS cannot read), which the stream retains until the work completes.
std::vector<Tensor> cuda_dot(const OpArgs&, cublasHandle_t, cudaStream_t);
std::vector<Tensor> cuda_scal(const OpArgs&, cublasHandle_t, cudaStream_t);
std::vector<Tensor> cuda_asum(const OpArgs&, cublasHandle_t, cudaStream_t);
std::vector<Tensor> cuda_nrm2(const OpArgs&, cublasHandle_t, cudaStream_t);
std::vector<Tensor> cuda_copy(const OpArgs&, cublasHandle_t, cudaStream_t);
} // namespace mensurflow::detail
