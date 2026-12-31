// The f32 reductions on Vulkan: reduce.comp, specialized per op.
#include "backends/vulkan/backend.hpp"
#include "backends/gpu.hpp"
#include "backends/vulkan/context.hpp"
#include "runtime/memory.hpp"
#include "tensor/layout.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>

namespace mensurflow {

static const uint32_t reduce_spirv[] = {
#include "backends/vulkan/reduction/reduce.spv.inc"
};
static const VulkanShader reduce_shader = {"reduce", reduce_spirv, sizeof(reduce_spirv), 2, sizeof(GpuReduceParams)};

void vulkan_reduce(int op, const Tensor& out, const Tensor& x, const GpuReduceParams& p, GpuLaunch launch, Device device) {
    VulkanContext& ctx = vulkan_context(device.index);
    std::lock_guard<std::mutex> guard(ctx.lock);
    const VulkanBuffer* bx = vulkan_view(ctx, x, "reduce", "x").buffer;
    const VkPhysicalDeviceLimits& limits = ctx.properties.limits;
    const uint32_t block = launch.block; // a power of two: the tree halves it
    if (block > std::min(limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0])) {
        block_too_large("reduce", block, std::min(limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0]),
                        device);
    }
    const uint64_t work = p.mode == 0 ? (p.outputs + block - 1) / block : uint64_t(p.outputs) * p.groups_per_out;
    const uint32_t groups = uint32_t(std::min<uint64_t>(work, std::min<uint32_t>(limits.maxComputeWorkGroupCount[0], 65535)));
    mark_used(device, {&x, &out});
    vulkan_enqueue(ctx, {&vulkan_pipeline(ctx, reduce_shader, {block, uint32_t(op)}),
                         {bx, &vulkan_output(ctx, out)},
                         1u << 1, // writes out
                         push_bytes(p),
                         {groups, 1, 1}});
}

} // namespace mensurflow
