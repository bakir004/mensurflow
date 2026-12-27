// Device-side packing for the CUDA BLAS kernels (pack.cpp): strided views copied into contiguous
// device memory on the caller's stream, never through the host: with cudaMemcpyAsync or
// cudaMemcpy2DAsync where a few of them do, else with a kernel of our own (jit.hpp). Used where cuBLAS cannot address a view in place (level1.cpp, level2.cpp).
#pragma once

#include "backends/merged_dims.hpp"
#include "mensurflow/tensor.hpp"

#include <cstdint>
#include <cuda_runtime.h>

namespace mensurflow::detail::cuda {

// Every element of a view with these dimensions, in row-major order, into contiguous dst: one kernel
// launch whatever the strides.
void copy_strided(float* dst, const float* src, const Dims& dims, cudaStream_t stream);

// dst[0, n) = src[0], src[stride], src[2 stride], ... into contiguous dst. A broadcast (stride 0)
// copies its one value and then doubles the filled prefix: log2(n) copies.
void pack_vector(float* dst, const float* src, std::int64_t n, std::int64_t stride,
                 cudaStream_t stream);

// A row-major copy of a rows x cols block whose element (r, c) is src[r * row_stride +
// c * col_stride] into contiguous dst [rows, cols]. Any non-negative strides: whole rows in one
// copy when they are contiguous, broadcasts by doubling, otherwise copy_strided.
void pack_block(float* dst, const float* src, std::int64_t rows, std::int64_t cols,
                std::int64_t row_stride, std::int64_t col_stride, cudaStream_t stream);

// pack_block of any 2-D view.
void pack_matrix(float* dst, const Tensor& t, cudaStream_t stream);

} // namespace mensurflow::detail::cuda
