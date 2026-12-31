// The Vulkan package: detection, and our own kernels (compute shaders next to each op's .cpp).
#pragma once

#include <mensurflow/blas/dot.hpp>
#include <mensurflow/blas/gemm.hpp>

#include "ops/elementwise/elementwise.hpp"
#include "tensor/layout.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace mensurflow {

// The name of every Vulkan GPU, in vkEnumeratePhysicalDevices() order, so vulkan:i is GPU i. Devices of
// type CPU (llvmpipe, SwiftShader) are skipped: the cpu device already runs on that hardware, faster.
// Empty without a Vulkan loader.
std::vector<std::string> vulkan_detect();

// Device memory, for src/runtime/memory.cpp. A buffer is a VulkanBuffer* (backends/vulkan/context.hpp).
void* vulkan_allocate(int index, size_t bytes, bool read_back);
void vulkan_release(int index, void* buffer);
void vulkan_upload(void* buffer, const void* values, size_t bytes);
void vulkan_download(const void* buffer, void* values, size_t bytes);

// Waits until vulkan:index has run every recorded dispatch (stream.cpp), for src/runtime/stream.cpp.
void vulkan_flush(int index);

// One entry function per op, called by the op's controller (src/ops/) after its checks. Each one also
// checks the limits only its GPU knows (workgroup size, shared memory) and throws std::invalid_argument.
Tensor vulkan_dot(const Tensor& x, const Tensor& y, const DotKernel& how);
Tensor vulkan_gemm(const Tensor& a, const Tensor& b, const Tensor* c, const GemmParams& what, const GemmKernel& how);

// The ops outside BLAS (see src/backends/gpu.hpp): f32 inputs already on `device`.
void vulkan_unary(UnaryOp op, const Tensor& out, const Tensor& x, float a, float b, GpuLaunch launch, Device device);
void vulkan_binary(BinaryOp op, const Tensor& out, const Tensor& x, const Tensor& y, float a, float b, GpuLaunch launch,
                   Device device);
// A reduction pass (src/backends/gpu.cpp builds the parameters; op is a ReduceOp's number).
void vulkan_reduce(int op, const Tensor& out, const Tensor& x, const GpuReduceParams& p, GpuLaunch launch, Device device);

} // namespace mensurflow
