#pragma once
#include "core/dispatcher.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <vector>

namespace mensurflow::detail {
std::vector<Tensor> cuda_sum(const OpArgs&, cublasHandle_t, cudaStream_t);
std::vector<Tensor> cuda_mean(const OpArgs&, cublasHandle_t, cudaStream_t);
std::vector<Tensor> cuda_max(const OpArgs&, cublasHandle_t, cudaStream_t);
std::vector<Tensor> cuda_min(const OpArgs&, cublasHandle_t, cudaStream_t);
std::vector<Tensor> cuda_axis_sum(const OpArgs&, cublasHandle_t, cudaStream_t);
std::vector<Tensor> cuda_axis_mean(const OpArgs&, cublasHandle_t, cudaStream_t);
} // namespace mensurflow::detail
