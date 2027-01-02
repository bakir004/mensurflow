// The Metal backend (macOS only): detection, and one entry function per op (blas/<op>.mm). Where Apple's
// Metal Performance Shaders has the kernel (gemm), we call it; what MPS lacks is built from what it has
// (dot is a 1-dimensional gemm). Like every backend entry, these get the user's arguments after the controller has checked them.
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

// The name of every Metal device, in MTLCopyAllDevices() order, so metal:i is entry i.
std::vector<std::string> metal_detect();

// Device memory, for src/runtime/memory.cpp. A buffer is a retained MTLBuffer (memory.mm).
void* metal_allocate(int index, size_t bytes);
void metal_release(void* buffer);
void metal_upload(void* buffer, const void* values, size_t bytes);
void metal_download(const void* buffer, void* values, size_t bytes);

// Waits until metal:index has run every encoded op (stream.mm), for src/runtime/stream.cpp.
void metal_flush(int index);

// ---- Ops ----

// MPSMatrixMultiplication on how.device. Tensors live on the host for now, so the inputs are copied into
// Metal buffers and the result back; per-device copies in Storage remove that (docs/FINAL_PLAN.md, 2.1).
Tensor metal_gemm(const Tensor& a, const Tensor& b, const Tensor* c, const GemmParams& what, const GemmKernel& how);
// alpha·op(A[i])·op(B[i]) for each i, as [batch, m, n]: A and B contiguous [batch, ., .] (gemm_strided_batched).
Tensor metal_gemm_batched(const Tensor& a, const Tensor& b, const GemmParams& what, const GemmKernel& how);

// The ops outside BLAS run our own kernels (src/backends/kernels/): src/backends/gpu.cpp builds each
// dispatch, this runs it (launch.mm).
void metal_launch(const GpuCall& call, Device device);
uint32_t metal_block_limit(const GpuCall& call, Device device); // the most threads call's pipeline takes
bool metal_matrix_units(Device device);                         // SIMD-group matrices (Apple7 or later)

} // namespace mensurflow
