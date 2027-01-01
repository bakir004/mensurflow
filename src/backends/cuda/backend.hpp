// The CUDA package: detection, BLAS through cuBLAS (the vendor's kernels), and our own kernels for what
// cuBLAS lacks (compiled at run time with NVRTC: context.hpp).
#pragma once

#include <mensurflow/blas/dot.hpp>
#include <mensurflow/blas/gemm.hpp>

#include "ops/elementwise/elementwise.hpp"
#include "backends/launch.hpp"
#include "tensor/layout.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace mensurflow {

// The name of every CUDA device, in CUDA's order, so cuda:i is CUDA device i. Empty without a driver.
std::vector<std::string> cuda_detect();

// Whether the CUDA runtime and cuBLAS can be loaded. A driver alone finds the GPUs but runs nothing.
bool cuda_blas_available();

// Device memory, for src/runtime/memory.cpp. A buffer is a device pointer.
void* cuda_allocate(int index, size_t bytes);
void cuda_release(int index, void* buffer);
void cuda_upload(int index, void* buffer, const void* values, size_t bytes);
void cuda_download(int index, const void* buffer, void* values, size_t bytes);

// Waits until cuda:index has run every recorded op, for src/runtime/stream.cpp.
void cuda_flush(int index);

// One entry function per op, called by the op's controller (src/ops/) after its checks.
Tensor cuda_dot(const Tensor& x, const Tensor& y, const DotKernel& how);
Tensor cuda_gemm(const Tensor& a, const Tensor& b, const Tensor* c, const GemmParams& what, const GemmKernel& how);
// alpha·op(A[i])·op(B[i]) for each i, as [batch, m, n]: A and B contiguous [batch, ., .] (gemm_strided_batched).
// alpha·op(A)·x + beta·y through cublasSgemv: A with contiguous rows or columns, op(A) with at least one
// column, x any positive stride, y contiguous.
Tensor cuda_gemv(const Tensor& a, bool trans_a, const Tensor& x, const Tensor* y, float alpha, float beta, Device device);
Tensor cuda_gemm_batched(const Tensor& a, const Tensor& b, const GemmParams& what, const GemmKernel& how);

// The ops outside BLAS run our own kernels (src/backends/kernels/), compiled with NVRTC: src/backends/gpu.cpp
// builds each dispatch, this runs it (launch.cpp).
void cuda_run(const GpuCall& call, Device device);

} // namespace mensurflow
