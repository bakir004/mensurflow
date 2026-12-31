// The Metal backend (macOS only): detection, and one entry function per op (blas/<op>.mm). Where Apple's
// Metal Performance Shaders has the kernel (gemm), we call it; what MPS lacks is built from what it has
// (dot is a 1-dimensional gemm). Like every backend entry, these get the user's arguments after the controller has checked them.
#pragma once

#include <mensurflow/blas/dot.hpp>
#include <mensurflow/blas/gemm.hpp>

#include "ops/elementwise/elementwise.hpp"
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

// The ops outside BLAS (see src/backends/gpu.hpp), with our own MSL kernels: f32 inputs on `device`.
void metal_unary(UnaryOp op, const Tensor& out, const Tensor& x, float a, float b, GpuLaunch launch, Device device);
void metal_binary(BinaryOp op, const Tensor& out, const Tensor& x, const Tensor& y, float a, float b, GpuLaunch launch,
                   Device device);
// A reduction pass (src/backends/gpu.cpp builds the parameters; op is a ReduceOp's number).
void metal_reduce(int op, const Tensor& out, const Tensor& x, const GpuReduceParams& p, GpuLaunch launch, Device device);

} // namespace mensurflow
