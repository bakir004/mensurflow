// The Vulkan stream: ops record dispatches into ctx.pending and return. The pending dispatches go to the GPU
// as one command buffer when there are `window` of them (without waiting) or when the host needs a result
// (vulkan_flush, which waits).
//
// Barriers: the scheduler (src/runtime/schedule.cpp) puts each dispatch of a submission at a level after
// every dispatch it depends on; the submission records level 0's dispatches, a barrier, level 1's, and so
// on, so independent dispatches run together. With DeviceOptions::schedule off, every dispatch is its own
// level: a barrier before each, in the program's order. Either way the submission starts with a barrier,
// which makes it wait for the submissions before it.
#include "backends/vulkan/backend.hpp"
#include "backends/vulkan/context.hpp"
#include "runtime/memory.hpp"
#include "runtime/schedule.hpp"
#include "runtime/stream.hpp"

#include <algorithm>
#include <numeric>
#include <utility>

namespace mensurflow {

// Dispatches per submission. Larger lets the GPU run longer without the host; it also keeps the buffers of
// all of them from being freed (or reused by the host) until the submission is done.
static constexpr size_t window = 128;

// Frees what a finished (or never submitted) submission used. Handles still null are skipped.
static void retire(VulkanContext& ctx, VulkanSubmission& s) {
    const VulkanFunctions& vk = *ctx.vk;
    if (s.fence) {
        vk.vkDestroyFence(ctx.device, s.fence, nullptr);
    }
    if (s.commands) {
        vk.vkFreeCommandBuffers(ctx.device, ctx.pool, 1, &s.commands);
    }
    if (s.pool) {
        vk.vkDestroyDescriptorPool(ctx.device, s.pool, nullptr);
    }
    if (s.timestamps) {
        vk.vkDestroyQueryPool(ctx.device, s.timestamps, nullptr);
    }
    s = {};
}

// The GPU time of a finished submission, in nanoseconds; 0 without timestamps.
static int64_t gpu_time(const VulkanContext& ctx, const VulkanSubmission& s) {
    uint64_t ticks[2] = {};
    if (!s.timestamps || ctx.vk->vkGetQueryPoolResults(ctx.device, s.timestamps, 0, 2, sizeof(ticks), ticks,
                                                        sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) {
        return 0;
    }
    const uint64_t mask = ctx.timestamp_bits >= 64 ? ~uint64_t(0) : (uint64_t(1) << ctx.timestamp_bits) - 1;
    const uint64_t span = (ticks[1] - ticks[0]) & mask; // the counter may wrap
    return int64_t(double(span) * double(ctx.properties.limits.timestampPeriod));
}

// Counts a finished submission's GPU time, tells the runtime its buffers are free, and frees what it used.
static void finish(VulkanContext& ctx, VulkanSubmission& s) {
    count_work(vulkan(ctx.index), 0, 0, 0, 0, gpu_time(ctx, s));
    const uint64_t batch = s.batch;
    retire(ctx, s);
    batch_finished(vulkan(ctx.index), batch);
}

// Retires the submissions at the front of the queue that have finished, without waiting.
static void retire_finished(VulkanContext& ctx) {
    while (!ctx.in_flight.empty() &&
           ctx.vk->vkGetFenceStatus(ctx.device, ctx.in_flight.front().fence) == VK_SUCCESS) {
        finish(ctx, ctx.in_flight.front());
        ctx.in_flight.pop_front();
    }
}

static void barrier(const VulkanContext& ctx, VkCommandBuffer commands, VkPipelineStageFlags to_stage,
                    VkAccessFlags to_access) {
    VkMemoryBarrier b = {};
    b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = to_access;
    ctx.vk->vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, to_stage, 0, 1, &b, 0, nullptr, 0,
                                 nullptr);
}

static VkDescriptorSet descriptor_set(VulkanContext& ctx, VkDescriptorPool pool, const VulkanDispatch& d) {
    const VulkanFunctions& vk = *ctx.vk;
    VkDescriptorSetAllocateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    info.descriptorPool = pool;
    info.descriptorSetCount = 1;
    info.pSetLayouts = &d.pipeline->set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    vulkan_check(vk.vkAllocateDescriptorSets(ctx.device, &info, &set), ctx, "vkAllocateDescriptorSets");
    std::vector<VkDescriptorBufferInfo> buffers(d.buffers.size());
    std::vector<VkWriteDescriptorSet> writes(d.buffers.size());
    for (uint32_t b = 0; b < d.buffers.size(); ++b) {
        buffers[b] = {d.buffers[b]->buffer, 0, VK_WHOLE_SIZE};
        writes[b] = {};
        writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[b].dstSet = set;
        writes[b].dstBinding = b;
        writes[b].descriptorCount = 1;
        writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[b].pBufferInfo = &buffers[b];
    }
    vk.vkUpdateDescriptorSets(ctx.device, uint32_t(writes.size()), writes.data(), 0, nullptr);
    return set;
}

// The level of each pending dispatch: from the scheduler, or each its own with the scheduler off.
static std::vector<int> levels_of(const VulkanContext& ctx) {
    std::vector<int> levels(ctx.pending.size());
    if (!device_options(vulkan(ctx.index)).schedule) {
        std::iota(levels.begin(), levels.end(), 0);
        return levels;
    }
    std::vector<BufferAccess> accesses(ctx.pending.size());
    for (size_t i = 0; i < ctx.pending.size(); ++i) {
        const VulkanDispatch& d = ctx.pending[i];
        for (uint32_t b = 0; b < d.buffers.size(); ++b) {
            (d.writes & (1u << b) ? accesses[i].writes : accesses[i].reads).push_back(d.buffers[b]);
        }
    }
    return schedule_levels(accesses);
}

// Records every pending dispatch into `s`, level by level, and submits it; does not wait.
static void record_and_submit(VulkanContext& ctx, VulkanSubmission& s) {
    const VulkanFunctions& vk = *ctx.vk;
    const std::vector<int> levels = levels_of(ctx);
    std::vector<size_t> order(ctx.pending.size()); // by level; the program's order within one
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return levels[x] < levels[y]; });
    uint32_t descriptors = 0;
    for (const VulkanDispatch& d : ctx.pending) {
        descriptors += d.pipeline->buffers;
    }
    VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptors};
    VkDescriptorPoolCreateInfo pool_info = {};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = uint32_t(ctx.pending.size());
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &size;
    vulkan_check(vk.vkCreateDescriptorPool(ctx.device, &pool_info, nullptr, &s.pool), ctx, "vkCreateDescriptorPool");

    VkCommandBufferAllocateInfo command_info = {};
    command_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    command_info.commandPool = ctx.pool;
    command_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_info.commandBufferCount = 1;
    vulkan_check(vk.vkAllocateCommandBuffers(ctx.device, &command_info, &s.commands), ctx, "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo begin = {};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vulkan_check(vk.vkBeginCommandBuffer(s.commands, &begin), ctx, "vkBeginCommandBuffer");
    if (ctx.timestamp_bits > 0) {
        VkQueryPoolCreateInfo query_info = {};
        query_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        query_info.queryCount = 2;
        vulkan_check(vk.vkCreateQueryPool(ctx.device, &query_info, nullptr, &s.timestamps), ctx, "vkCreateQueryPool");
        vk.vkCmdResetQueryPool(s.commands, s.timestamps, 0, 2);
    }

    int64_t barriers = 0;
    bool started = false;
    for (size_t i = 0; i < order.size(); ++i) {
        VulkanDispatch& d = ctx.pending[order[i]];
        const VkDescriptorSet set = descriptor_set(ctx, s.pool, d);
        if (i == 0 || levels[order[i]] != levels[order[i - 1]]) {
            // The dispatches from here on may read or overwrite what those before wrote or read, in this
            // submission or (the first barrier) an earlier one.
            barrier(ctx, s.commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            ++barriers;
        }
        if (!started && s.timestamps) { // after the first barrier: earlier submissions are not counted
            vk.vkCmdWriteTimestamp(s.commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s.timestamps, 0);
            started = true;
        }
        vk.vkCmdBindPipeline(s.commands, VK_PIPELINE_BIND_POINT_COMPUTE, d.pipeline->pipeline);
        vk.vkCmdBindDescriptorSets(s.commands, VK_PIPELINE_BIND_POINT_COMPUTE, d.pipeline->layout, 0, 1, &set, 0,
                                   nullptr);
        if (!d.push.empty()) {
            vk.vkCmdPushConstants(s.commands, d.pipeline->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                  uint32_t(d.push.size()), d.push.data());
        }
        vk.vkCmdDispatch(s.commands, d.groups[0], d.groups[1], d.groups[2]);
    }
    if (s.timestamps) {
        vk.vkCmdWriteTimestamp(s.commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s.timestamps, 1);
    }
    // Shader writes must be visible to the host once the fence signals.
    barrier(ctx, s.commands, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    vulkan_check(vk.vkEndCommandBuffer(s.commands), ctx, "vkEndCommandBuffer");

    VkFenceCreateInfo fence_info = {};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vulkan_check(vk.vkCreateFence(ctx.device, &fence_info, nullptr, &s.fence), ctx, "vkCreateFence");
    VkSubmitInfo submit = {};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &s.commands;
    vulkan_check(vk.vkQueueSubmit(ctx.queue, 1, &submit, s.fence), ctx, "vkQueueSubmit");
    count_work(vulkan(ctx.index), 0, 0, 0, barriers);
}

static void submit_pending(VulkanContext& ctx) {
    if (ctx.pending.empty()) {
        return;
    }
    VulkanSubmission s;
    try {
        record_and_submit(ctx, s);
    } catch (...) { // the pending dispatches are dropped with what was made for them
        ctx.pending.clear();
        retire(ctx, s);
        throw;
    }
    ctx.pending.clear();
    s.batch = batch_submitted(vulkan(ctx.index));
    ctx.in_flight.push_back(std::move(s));
    count_work(vulkan(ctx.index), 0, 1, 0);
}

void vulkan_enqueue(VulkanContext& ctx, VulkanDispatch dispatch) {
    ctx.pending.push_back(std::move(dispatch));
    count_work(vulkan(ctx.index), 1, 0, 0);
    if (ctx.pending.size() >= window) {
        submit_pending(ctx);
        retire_finished(ctx);
    }
}

void vulkan_flush(int index) {
    VulkanContext& ctx = vulkan_context(index);
    std::lock_guard<std::mutex> guard(ctx.lock);
    if (ctx.pending.empty() && ctx.in_flight.empty()) {
        return;
    }
    submit_pending(ctx);
    std::vector<VkFence> fences;
    for (const VulkanSubmission& s : ctx.in_flight) {
        fences.push_back(s.fence);
    }
    const VkResult waited =
        ctx.vk->vkWaitForFences(ctx.device, uint32_t(fences.size()), fences.data(), VK_TRUE, UINT64_MAX);
    count_work(vulkan(index), 0, 0, 1);
    for (VulkanSubmission& s : ctx.in_flight) {
        if (waited == VK_SUCCESS) {
            finish(ctx, s);
        } else {
            retire(ctx, s);
        }
    }
    ctx.in_flight.clear();
    vulkan_check(waited, ctx, "vkWaitForFences");
}

} // namespace mensurflow
