// The elementwise ops on Vulkan: one shader (map.comp) for every f32 op, specialized per op.
#include "backends/vulkan/backend.hpp"
#include "backends/gpu.hpp"
#include "backends/vulkan/context.hpp"
#include "runtime/memory.hpp"
#include "tensor/layout.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>

namespace mensurflow {

static const uint32_t map_spirv[] = {
#include "backends/vulkan/elementwise/map.spv.inc"
};
static const VulkanShader map_shader = {"map", map_spirv, sizeof(map_spirv), 3, sizeof(GpuMapParams)};

// out = op(x[, y]) with the shape they broadcast to; y null for a unary op (the shader then reads x twice).
static void run_map(const char* op, int code, const Tensor& out, const Tensor& x, const Tensor* y, float a, float b,
                    GpuLaunch launch, Device device) {
    if (numel(out) == 0) {
        return;
    }
    const GpuMapParams params = gpu_map_params(op, map_loop(out, {&x, y}), a, b);
    VulkanContext& ctx = vulkan_context(device.index);
    std::lock_guard<std::mutex> guard(ctx.lock);
    const VulkanBuffer* bx = vulkan_view(ctx, x, op, "x").buffer;
    const VulkanBuffer* by = y ? vulkan_view(ctx, *y, op, "y").buffer : bx;
    const VkPhysicalDeviceLimits& limits = ctx.properties.limits;
    if (launch.block > std::min(limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0])) {
        block_too_large(op, launch.block, std::min(limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0]),
                        device);
    }
    const uint32_t block = launch.block;
    const uint32_t groups = map_groups(params.n, launch, std::min<uint32_t>(limits.maxComputeWorkGroupCount[0], 65535));
    mark_used(device, {&x, y, &out});
    vulkan_enqueue(ctx, {&vulkan_pipeline(ctx, map_shader, {block, uint32_t(code)}),
                         {bx, by, &vulkan_output(ctx, out)},
                         1u << 2, // writes out
                         push_bytes(params),
                         {groups, 1, 1}});
}

void vulkan_unary(UnaryOp op, const Tensor& out, const Tensor& x, float a, float b, GpuLaunch launch, Device device) {
    run_map(name_of(op), int(op), out, x, nullptr, a, b, launch, device);
}

void vulkan_binary(BinaryOp op, const Tensor& out, const Tensor& x, const Tensor& y, float a, float b, GpuLaunch launch,
                   Device device) {
    run_map(name_of(op), int(op), out, x, &y, a, b, launch, device);
}

} // namespace mensurflow
