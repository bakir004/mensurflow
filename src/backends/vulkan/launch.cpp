// Running our kernels (src/backends/kernels/) on Vulkan: each variant's SPIR-V was compiled at build time
// (cmake/vulkan_kernels.cmake); the block size and the op are specialization constants 0 and 1.
#include "backends/gpu.hpp"
#include "backends/launch.hpp"
#include "backends/vulkan/backend.hpp"
#include "backends/vulkan/context.hpp"
#include "runtime/memory.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace mensurflow {

static const VulkanKernelCode& kernel_code(const std::string& name) {
    for (const VulkanKernelCode* k = vulkan_kernel_codes; k->name; ++k) {
        if (name == k->name) {
            return *k;
        }
    }
    throw std::logic_error("mensurflow: internal: no Vulkan kernel " + name + " (cmake/vulkan_kernels.cmake lists them)");
}

uint32_t vulkan_block_limit(Device device) {
    const VkPhysicalDeviceLimits& limits = vulkan_context(device.index).properties.limits;
    return std::min(limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0]);
}

void vulkan_launch(const GpuCall& call, Device device) {
    const VulkanKernelCode& code = kernel_code(std::string(call.kernel) + "_" + call.variant);
    VulkanContext& ctx = vulkan_context(device.index);
    std::lock_guard<std::mutex> guard(ctx.lock);
    if ((code.int64 && !ctx.int64) || (code.bytes && !ctx.bytes)) {
        throw std::runtime_error("mensurflow: " + ctx.name + " cannot run " + call.kernel + " on these dtypes: it lacks " +
                                 (code.int64 && !ctx.int64 ? "64-bit integers in shaders (shaderInt64)"
                                                           : "byte buffers (VK_KHR_8bit_storage)"));
    }
    const VkPhysicalDeviceLimits& limits = ctx.properties.limits;
    const uint32_t most = std::min(limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0]);
    if (call.block > most) {
        block_too_large(call.kernel, call.block, most, device);
    }
    const VulkanShader shader = {code.name, code.words, code.size, uint32_t(call.buffers.size()),
                                 uint32_t(call.params.size())};
    VulkanDispatch dispatch = {&vulkan_pipeline(ctx, shader, {call.block, call.op}), {}, 0, call.params,
                               {std::min(call.groups, limits.maxComputeWorkGroupCount[0]), 1, 1}};
    for (size_t i = 0; i < call.buffers.size(); ++i) {
        dispatch.buffers.push_back(&vulkan_output(ctx, *call.buffers[i].tensor));
        dispatch.writes |= call.buffers[i].writes ? 1u << i : 0u;
        mark_used(device, {call.buffers[i].tensor});
    }
    vulkan_enqueue(ctx, std::move(dispatch));
}

} // namespace mensurflow
