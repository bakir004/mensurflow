#pragma once
#include "core/dispatcher.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace mensurflow::detail {
// Returns device packing buffers that the stream retains until completion.
std::vector<Tensor> cuda_matrix(const OpArgs&, cublasHandle_t, cudaStream_t);
}
