// BLAS level 2 on CUDA through cuBLAS: matvec, gemv and ger (level2.cpp).
#pragma once
#include "core/dispatcher.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <vector>

namespace mensurflow::detail {
// Each queues its work on `stream` and returns the device workspace it allocated (packed copies of
// views cuBLAS cannot read), which the stream retains until the work completes.
std::vector<Tensor> cuda_matvec(const OpArgs&, cublasHandle_t, cudaStream_t);
std::vector<Tensor> cuda_gemv(const OpArgs&, cublasHandle_t, cudaStream_t);
std::vector<Tensor> cuda_ger(const OpArgs&, cublasHandle_t, cudaStream_t);
} // namespace mensurflow::detail
