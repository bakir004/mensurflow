// The Vulkan package: detection, and our own kernels (compute shaders next to each op's .cpp).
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
Tensor vulkan_gemm(const Tensor& a, const Tensor& b, const Tensor* c, const GemmParams& what, const GemmKernel& how);
// The same for a batch: A and B [batch, ., .] with strided matrices, no C; workgroup z takes matrix z.
inline Tensor vulkan_gemm_batched(const Tensor& a, const Tensor& b, const GemmParams& what, const GemmKernel& how) {
    return vulkan_gemm(a, b, nullptr, what, how);
}

// The ops outside BLAS run our own kernels (src/backends/kernels/): src/backends/gpu.cpp builds each
// dispatch, this runs it (launch.cpp).
void vulkan_launch(const GpuCall& call, Device device);
uint32_t vulkan_block_limit(Device device); // the most threads a workgroup has

} // namespace mensurflow
