// dot on Vulkan: partial sums per workgroup (dot.comp), then the same shader adds the partial sums, in
// passes, until one is left. All passes are one submission.
#include "backends/vulkan/backend.hpp"
#include "backends/vulkan/context.hpp"
#include "runtime/memory.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace mensurflow {

static const uint32_t dot_spirv[] = {
#include "backends/vulkan/blas/dot.spv.inc"
};
static const VulkanShader dot_shader = {"dot", dot_spirv, sizeof(dot_spirv), 3, 5 * sizeof(uint32_t)};

struct DotPush { // dot.comp's push constants
    uint32_t n, x_off, x_stride, y_off, y_stride;
};

static void check_block(const VulkanContext& ctx, int block) {
    const VkPhysicalDeviceLimits& limits = ctx.properties.limits;
    const uint32_t most = std::min(limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0]);
    if (uint32_t(block) > most) {
        throw std::invalid_argument("mensurflow: dot: block = " + std::to_string(block) + " does not fit " +
                                    ctx.name + ", which has at most " + std::to_string(most) + " threads per workgroup");
    }
}

// The groups one pass needs for `n` elements, capped at what the GPU can launch (the shader walks the
// rest in steps of the grid).
static uint32_t groups_for(const VulkanContext& ctx, int64_t n, int64_t span) {
    return uint32_t(std::min<int64_t>((n + span - 1) / span, ctx.properties.limits.maxComputeWorkGroupCount[0]));
}

Tensor vulkan_dot(const Tensor& x, const Tensor& y, const DotKernel& how) {
    const int64_t n = x.shape[0];
    VulkanContext& ctx = vulkan_context(how.device.index);
    const int block = how.block ? how.block : 256;
    const int items = how.items ? how.items : 8;
    check_block(ctx, block);

    Tensor out = device_empty({}, how.device); // the sum, a 0-d tensor that stays on this GPU

    std::lock_guard<std::mutex> guard(ctx.lock);
    const VulkanView vx = vulkan_view(ctx, x, "dot", "x");
    const VulkanView vy = vulkan_view(ctx, y, "dot", "y");

    // Each pass writes the partial sums into a new GPU tensor, which the next pass reads; the last pass
    // writes into out. The partial sums' buffers outlive their tensors until the GPU is done (mark_used).
    const auto sums_for = [&](uint32_t count) { return count == 1 ? out : device_empty({int64_t(count)}, how.device); };

    // The first pass: x·y with the call's block and items. At least one group, so n = 0 writes a 0.
    uint32_t groups = std::max<uint32_t>(1, groups_for(ctx, n, int64_t(block) * items));
    Tensor partial = sums_for(groups);
    mark_used(how.device, {&x, &y, &partial});
    vulkan_enqueue(ctx, {&vulkan_pipeline(ctx, dot_shader, {uint32_t(block), uint32_t(items), 1}),
                         {vx.buffer, vy.buffer, &vulkan_output(ctx, partial)},
                         1u << 2, // writes the partial sums
                         push_bytes(DotPush{uint32_t(n), vx.offset, vx.strides[0], vy.offset, vy.strides[0]}),
                         {groups, 1, 1}});

    // Then sum the partial sums with a fixed shape, 256 × 8 per group, until one is left.
    const uint32_t sum_block = std::min<uint32_t>(256, ctx.properties.limits.maxComputeWorkGroupInvocations);
    const VulkanPipeline& sum = vulkan_pipeline(ctx, dot_shader, {sum_block, 8, 0});
    while (groups > 1) {
        const uint32_t count = groups;
        groups = groups_for(ctx, count, int64_t(sum_block) * 8);
        Tensor next = sums_for(groups);
        const VulkanBuffer& from = vulkan_output(ctx, partial);
        mark_used(how.device, {&partial, &next});
        vulkan_enqueue(ctx, {&sum,
                             {&from, &from, &vulkan_output(ctx, next)},
                             1u << 2,
                             push_bytes(DotPush{count, 0, 1, 0, 1}),
                             {groups, 1, 1}});
        partial = next;
    }
    return out; // the GPU has not run it yet: item(out) waits for it
}

} // namespace mensurflow
