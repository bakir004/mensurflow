// Elementwise ops on CUDA through our own kernels (kernels/elementwise.cu): relu.
#pragma once
#include "core/dispatcher.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <vector>

namespace mensurflow::detail {
// Queues relu on `stream`. Reads any view in place and allocates no workspace, so it returns none.
std::vector<Tensor> cuda_relu(const OpArgs&, cublasHandle_t, cudaStream_t);
} // namespace mensurflow::detail
