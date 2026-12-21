// Batching, submission, synchronization and transfers (see stream.hpp).
#include "backends/vulkan/core/stream.hpp"

#include "backends/vulkan/core/device.hpp"
#include "backends/vulkan/core/memory.hpp"
#include "mensurflow/trace.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace mensurflow::vk {

namespace {

// Descriptor sets per batch; a batch is submitted when it has used them all. Each launch uses one.
constexpr std::uint32_t sets_per_batch = 256;
// Storage-buffer descriptors per batch: room for kernels with up to 8 buffers on average.
constexpr std::uint32_t buffers_per_batch = sets_per_batch * 8;
// Batches recorded or in flight at once. With more, the stream waits for the oldest.
constexpr std::size_t max_batches = 8;

constexpr VkPipelineStageFlags gpu_stages =
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
constexpr VkAccessFlags gpu_writes = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;

// Commands one batch holds before it is submitted; bounds the O(n) conflict check per command.
constexpr std::size_t max_pending = 1024;

std::string hex(VkBuffer buffer) {
    char text[32];
    std::snprintf(text, sizeof text, "%p", reinterpret_cast<void*>(buffer));
    return text;
}

VulkanBuffer& vulkan(detail::Buffer& buffer) { return static_cast<VulkanBuffer&>(buffer); }

const VulkanBuffer& vulkan(const detail::Buffer& buffer) {
    return static_cast<const VulkanBuffer&>(buffer);
}

} // namespace

bool serial_schedule_forced() { return gpu_schedule() == GpuSchedule::Serial; }

Stream::Stream(Device& device) : device_(device), gpu_lane_("GPU " + to_string(device.id())) {
    const VkDevice vk_device = device.handle();

    auto pool = make<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    pool.flags =
        VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool.queueFamilyIndex = device.queue_family();
    VkCommandPool command_pool = VK_NULL_HANDLE;
    check(vkCreateCommandPool(vk_device, &pool, nullptr, &command_pool), "vkCreateCommandPool");
    command_pool_ = CommandPool(vk_device, command_pool);

    auto type = make<VkSemaphoreTypeCreateInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO);
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type.initialValue = 0;
    auto semaphore = make<VkSemaphoreCreateInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO);
    semaphore.pNext = &type;
    VkSemaphore timeline = VK_NULL_HANDLE;
    check(vkCreateSemaphore(vk_device, &semaphore, nullptr, &timeline), "vkCreateSemaphore");
    timeline_ = Semaphore(vk_device, timeline);
}

Stream::~Stream() {
    // Nothing may be destroyed while the GPU still runs it. Errors are swallowed: a lost device
    // must not turn into std::terminate during static destruction.
    try {
        synchronize();
    } catch (...) {
    }
}

std::uint64_t Stream::completed() const {
    std::uint64_t value = 0;
    check(vkGetSemaphoreCounterValue(device_.handle(), timeline_.get(), &value),
          "vkGetSemaphoreCounterValue");
    return value;
}

bool Completion::ready() const { return stream_ == nullptr || stream_->completed() >= value_; }

void Completion::wait() const {
    if (stream_ != nullptr) {
        stream_->wait(value_);
    }
}

Stream::Stats Stream::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

StreamStats Stream::counters() const {
    const Stats s = stats();
    StreamStats out;
    out.dispatches = s.dispatches;
    out.transfers = s.transfers;
    out.submits = s.submits;
    out.waits = s.waits;
    out.barriers = s.barriers;
    out.barriers_saved = s.barriers_saved;
    out.levels = s.levels;
    return out;
}

Stream::Batch& Stream::open_batch() {
    if (open_ != nullptr) {
        return *open_;
    }
    MENSURFLOW_TRACE("vk::open batch", device_.id());
    const VkDevice vk_device = device_.handle();
    Batch* batch = nullptr;

    // Reuse a batch the GPU has finished, or make a new one, or wait for the oldest.
    const std::uint64_t done = completed();
    for (auto& candidate : batches_) {
        if (candidate->value <= done) {
            batch = candidate.get();
            MENSURFLOW_TRACE_DETAIL(candidate->value == 0
                                        ? std::string("reused an idle command buffer")
                                        : "reused the command buffer of finished batch " +
                                              std::to_string(candidate->value));
            break;
        }
    }
    if (batch == nullptr && batches_.size() < max_batches) {
        auto fresh = std::make_unique<Batch>();
        auto info =
            make<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
        info.commandPool = command_pool_.get();
        info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        info.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(vk_device, &info, &fresh->commands),
              "vkAllocateCommandBuffers");

        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, buffers_per_batch};
        auto pool = make<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        pool.maxSets = sets_per_batch;
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &size;
        VkDescriptorPool descriptors = VK_NULL_HANDLE;
        check(vkCreateDescriptorPool(vk_device, &pool, nullptr, &descriptors),
              "vkCreateDescriptorPool");
        fresh->descriptors = DescriptorPool(vk_device, descriptors);
        batches_.push_back(std::move(fresh));
        batch = batches_.back().get();
        MENSURFLOW_TRACE_DETAIL("new command buffer and descriptor pool (" +
                                std::to_string(batches_.size()) + " of " +
                                std::to_string(max_batches) + ")");
    }
    if (batch == nullptr) {
        auto oldest = std::min_element(batches_.begin(), batches_.end(),
                                       [](auto& a, auto& b) { return a->value < b->value; });
        MENSURFLOW_TRACE_DETAIL("all " + std::to_string(max_batches) +
                                " command buffers in flight: waits for the oldest, batch " +
                                std::to_string((*oldest)->value));
        wait_locked((*oldest)->value);
        batch = oldest->get();
    }

    collect_times(*batch); // its timestamps are about to be overwritten
    check(vkResetCommandBuffer(batch->commands, 0), "vkResetCommandBuffer");
    check(vkResetDescriptorPool(vk_device, batch->descriptors.get(), 0), "vkResetDescriptorPool");
    batch->sets_used = 0;
    batch->dispatches = 0;
    batch->transfers = 0;
    batch->value = next_value_++;
    MENSURFLOW_TRACE_DETAIL("this is batch " + std::to_string(batch->value) +
                            "; commands are recorded into it until it is submitted");
    auto begin = make<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(batch->commands, &begin), "vkBeginCommandBuffer");
    open_ = batch;
    recording_ = batch->value;
    return *batch;
}

std::string Stream::enqueue(Batch& batch, Batch::Pending command) {
    // The level: one past every earlier command of the batch it must wait for.
    std::uint32_t level = 0;
    std::string reason = "level 0: depends on nothing earlier in the batch";
    if (serial_schedule_forced()) {
        level = static_cast<std::uint32_t>(batch.pending.size());
        reason = "level " + std::to_string(level) + ": serial schedule, a barrier before every command";
    } else {
        for (std::size_t i = 0; i < batch.pending.size(); ++i) {
            const Batch::Pending& earlier = batch.pending[i];
            if (earlier.level + 1 <= level) {
                continue; // cannot raise the level
            }
            for (const Batch::Use& use : command.uses) {
                const auto hazard = [&]() -> const char* {
                    for (const Batch::Use& old : earlier.uses) {
                        if (use.buffer != old.buffer || use.end <= old.begin ||
                            old.end <= use.begin || (!use.write && !old.write)) {
                            continue;
                        }
                        return !use.write ? "RAW" : old.write ? "WAW" : "WAR";
                    }
                    return nullptr;
                }();
                if (hazard != nullptr) {
                    level = earlier.level + 1;
                    reason = "level " + std::to_string(level) + ": " + hazard + " with command " +
                             std::to_string(i) + " (" + earlier.name + ") on buffer " +
                             hex(use.buffer);
                    break;
                }
            }
        }
    }
    command.level = level;
    batch.levels = std::max(batch.levels, level + 1);
    batch.pending.push_back(std::move(command));
    if (batch.pending.size() >= max_pending) {
        submit_open();
    }
    return reason;
}

void Stream::barrier(VkCommandBuffer commands, bool compute_before, bool transfer_before,
                     bool compute_after, bool transfer_after) {
    auto memory = make<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    memory.srcAccessMask = gpu_writes;
    memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(commands, gpu_stages, gpu_stages, 0, 1, &memory, 0, nullptr, 0, nullptr);
    ++stats_.barriers;
    stats_.transfer_to_compute += transfer_before && compute_after;
    stats_.transfer_to_transfer += transfer_before && transfer_after;
    stats_.compute_to_compute += compute_before && compute_after;
    stats_.compute_to_transfer += compute_before && transfer_after;
}

void Stream::record_pending(Batch& batch) {
    if (batch.pending.empty()) {
        return;
    }
    std::vector<std::vector<std::size_t>> by_level(batch.levels);
    for (std::size_t i = 0; i < batch.pending.size(); ++i) {
        by_level[batch.pending[i].level].push_back(i); // program order within a level
    }
    bool compute_before = last_compute_, transfer_before = last_transfer_;
    for (std::uint32_t level = 0; level < batch.levels; ++level) {
        bool compute = false, transfer = false;
        for (std::size_t i : by_level[level]) {
            (batch.pending[i].work == Work::Compute ? compute : transfer) = true;
        }
        if (level > 0 || recorded_before_) {
            barrier(batch.commands, compute_before, transfer_before, compute, transfer);
        }
        for (std::size_t i : by_level[level]) {
            Batch::Pending& command = batch.pending[i];
            const int timed = time_begin(batch);
            command.record(batch.commands);
            if (timed >= 0) {
                time_end(batch, timed, std::move(command.name),
                         std::move(command.detail) + " · level " + std::to_string(level),
                         command.bytes);
            }
        }
        compute_before = compute;
        transfer_before = transfer;
    }
    recorded_before_ = true;
    last_compute_ = compute_before;
    last_transfer_ = transfer_before;
    stats_.levels += batch.levels;
    stats_.barriers_saved += batch.pending.size() - batch.levels;
    batch.pending.clear();
    batch.levels = 0;
}

void Stream::submit_open() {
    if (open_ == nullptr) {
        return;
    }
    Batch& batch = *open_;
    open_ = nullptr;
    recording_ = 0;
    MENSURFLOW_TRACE("vk::submit", device_.id());
    MENSURFLOW_TRACE_DETAIL("batch " + std::to_string(batch.value) + ": " +
                            std::to_string(batch.dispatches) + " dispatches, " +
                            std::to_string(batch.transfers) +
                            " transfers; vkQueueSubmit returns at once, the GPU signals timeline " +
                            "value " + std::to_string(batch.value) + " when it finishes");
    MENSURFLOW_TRACE_DETAIL(std::to_string(batch.pending.size()) + " commands in " +
                            std::to_string(batch.levels) + " dependency levels: " +
                            std::to_string(batch.levels > 0 ? batch.levels - 1 : 0) +
                            " barriers between them instead of " +
                            std::to_string(batch.pending.empty() ? 0 : batch.pending.size() - 1));
    record_pending(batch);

    // Make the batch's writes visible to host reads that happen after the timeline wait.
    auto to_host = make<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    to_host.srcAccessMask = gpu_writes;
    to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(batch.commands, gpu_stages, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &to_host, 0,
                         nullptr, 0, nullptr);
    check(vkEndCommandBuffer(batch.commands), "vkEndCommandBuffer");

    auto timeline =
        make<VkTimelineSemaphoreSubmitInfo>(VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO);
    timeline.signalSemaphoreValueCount = 1;
    timeline.pSignalSemaphoreValues = &batch.value;
    const VkSemaphore semaphore = timeline_.get();
    auto submit = make<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    submit.pNext = &timeline;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &batch.commands;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &semaphore;
    {
        // A VkQueue must not be used from two threads at once; the device may hand the same queue
        // to several streams later.
        std::lock_guard<std::mutex> queue_lock(device_.queue_mutex());
        const VkResult result = vkQueueSubmit(device_.queue(), 1, &submit, VK_NULL_HANDLE);
        if (result == VK_ERROR_DEVICE_LOST) {
            device_.mark_lost();
        }
        check(result, "vkQueueSubmit");
    }
    submitted_ = batch.value;
    ++stats_.submits;
}

Completion Stream::flush() {
    std::lock_guard<std::mutex> lock(mutex_);
    submit_open();
    return Completion(*this, submitted_);
}

void Stream::wait_locked(std::uint64_t value) {
    if (value == 0) {
        return;
    }
    if (open_ != nullptr && value >= open_->value) {
        submit_open();
    }
    const std::uint64_t now = completed();
    if (now >= value) {
        collect_finished();
        return;
    }
    // The host blocks: this span's length is GPU time the host could not hide.
    MENSURFLOW_TRACE("vk::wait", device_.id());
    MENSURFLOW_TRACE_DETAIL("host blocks until the timeline reaches " + std::to_string(value) +
                            " (the GPU has finished up to " + std::to_string(now) + ")");
    auto info = make<VkSemaphoreWaitInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO);
    const VkSemaphore semaphore = timeline_.get();
    info.semaphoreCount = 1;
    info.pSemaphores = &semaphore;
    info.pValues = &value;
    const VkResult result =
        vkWaitSemaphores(device_.handle(), &info, std::numeric_limits<std::uint64_t>::max());
    if (result == VK_ERROR_DEVICE_LOST) {
        device_.mark_lost();
    }
    check(result, "vkWaitSemaphores");
    ++stats_.waits;
    collect_finished();
}

void Stream::wait(std::uint64_t value) {
    std::lock_guard<std::mutex> lock(mutex_);
    wait_locked(value);
}

void Stream::synchronize() {
    std::lock_guard<std::mutex> lock(mutex_);
    submit_open();
    wait_locked(submitted_);
}

VkDescriptorSet Stream::allocate_set(VkDescriptorSetLayout layout) {
    for (int attempt = 0; attempt < 2; ++attempt) {
        Batch& batch = open_batch();
        if (batch.sets_used < sets_per_batch) {
            auto info =
                make<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
            info.descriptorPool = batch.descriptors.get();
            info.descriptorSetCount = 1;
            info.pSetLayouts = &layout;
            VkDescriptorSet set = VK_NULL_HANDLE;
            const VkResult result = vkAllocateDescriptorSets(device_.handle(), &info, &set);
            if (result == VK_SUCCESS) {
                ++batch.sets_used;
                return set;
            }
            if (result != VK_ERROR_OUT_OF_POOL_MEMORY && result != VK_ERROR_FRAGMENTED_POOL) {
                check(result, "vkAllocateDescriptorSets");
            }
        }
        submit_open(); // the batch is full: send it and start a new one
    }
    throw std::runtime_error("Vulkan: a kernel binds more buffers than a descriptor pool holds");
}

void Stream::launch(const LaunchDesc& launch) {
    MENSURFLOW_TRACE("vk::dispatch", device_.id());
    device_.check_not_lost();
    if (launch.grid.x == 0 || launch.grid.y == 0 || launch.grid.z == 0) {
        return; // nothing to compute
    }
    const DeviceCaps& caps = device_.caps();
    if (launch.grid.x > caps.max_group_count[0] || launch.grid.y > caps.max_group_count[1] ||
        launch.grid.z > caps.max_group_count[2]) {
        throw std::invalid_argument(std::string("Vulkan: ") + launch.shader->name +
                                    " launched with more workgroups than the device allows");
    }
    if (launch.push_bytes > caps.max_push_constants) {
        throw std::invalid_argument(std::string("Vulkan: ") + launch.shader->name +
                                    " has more push-constant bytes than the device allows");
    }

    const ComputePipeline& pipeline = device_.pipelines().get(
        {launch.shader, launch.binding_count, launch.push_bytes,
         std::vector<std::uint32_t>(launch.specialization,
                                    launch.specialization + launch.specialization_count)});

    std::lock_guard<std::mutex> lock(mutex_);
    const VkDescriptorSet set = allocate_set(pipeline.set_layout.get());
    Batch& batch = *open_; // allocate_set opened it

    std::vector<VkDescriptorBufferInfo> infos(launch.binding_count);
    std::vector<VkWriteDescriptorSet> writes(launch.binding_count);
    for (std::uint32_t i = 0; i < launch.binding_count; ++i) {
        VulkanBuffer* buffer = launch.bindings[i].buffer;
        if (buffer == nullptr || buffer->handle() == VK_NULL_HANDLE) {
            throw std::invalid_argument(std::string("Vulkan: ") + launch.shader->name +
                                        " was given an empty buffer as argument " +
                                        std::to_string(i));
        }
        const VkDeviceSize range =
            std::min<VkDeviceSize>(buffer->capacity(), caps.max_storage_buffer_range);
        infos[i] = {buffer->handle(), 0, range};
        writes[i] = make<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
        buffer->mark_used(batch.value);
    }
    vkUpdateDescriptorSets(device_.handle(), launch.binding_count, writes.data(), 0, nullptr);

    Batch::Pending command;
    command.work = Work::Compute;
    for (std::uint32_t i = 0; i < launch.binding_count; ++i) {
        // The shader may touch any part of a bound buffer: the whole buffer is its range.
        const VulkanBuffer* buffer = launch.bindings[i].buffer;
        command.uses.push_back({buffer->handle(), 0, static_cast<std::size_t>(buffer->capacity()),
                                launch.bindings[i].access != Access::Read});
    }
    const std::string grid = std::to_string(launch.grid.x) + "x" + std::to_string(launch.grid.y) +
                             "x" + std::to_string(launch.grid.z) + " workgroups";
    command.name = std::string("gpu:") + launch.shader->name;
    command.detail = grid;
    const VkPipeline vk_pipeline = pipeline.pipeline.get();
    const VkPipelineLayout layout = pipeline.layout.get();
    std::vector<std::byte> push(static_cast<const std::byte*>(launch.push),
                                static_cast<const std::byte*>(launch.push) + launch.push_bytes);
    const Grid groups = launch.grid;
    command.record = [vk_pipeline, layout, set, push = std::move(push),
                      groups](VkCommandBuffer commands) {
        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, vk_pipeline);
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0,
                                nullptr);
        if (!push.empty()) {
            vkCmdPushConstants(commands, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               static_cast<std::uint32_t>(push.size()), push.data());
        }
        vkCmdDispatch(commands, groups.x, groups.y, groups.z);
    };
    MENSURFLOW_TRACE_DETAIL(std::string(launch.shader->name) + ", " + grid + ", " +
                            std::to_string(launch.binding_count) + " buffers bound in place");
    MENSURFLOW_TRACE_DETAIL("queued in batch " + std::to_string(batch.value) +
                            " (not yet recorded or running)");
    ++stats_.dispatches;
    ++batch.dispatches;
    [[maybe_unused]] const std::string level = enqueue(batch, std::move(command));
    MENSURFLOW_TRACE_DETAIL(level);
}

void Stream::fill_zero(VulkanBuffer& dst, std::size_t offset, std::size_t bytes) {
    if (bytes == 0) {
        return;
    }
    MENSURFLOW_TRACE("vk::fill", device_.id());
    MENSURFLOW_TRACE_BYTES(bytes);
    std::lock_guard<std::mutex> lock(mutex_);
    Batch& batch = open_batch();
    MENSURFLOW_TRACE_DETAIL("vkCmdFillBuffer with zeros, queued in batch " +
                            std::to_string(batch.value));
    Batch::Pending command;
    command.work = Work::Transfer;
    command.uses.push_back({dst.handle(), offset, offset + bytes, true});
    command.name = "gpu:fill";
    command.detail = "zeros";
    command.bytes = static_cast<std::int64_t>(bytes);
    const VkBuffer target = dst.handle();
    command.record = [target, offset, bytes](VkCommandBuffer commands) {
        vkCmdFillBuffer(commands, target, offset, bytes, 0);
    };
    dst.mark_used(batch.value);
    ++stats_.transfers;
    ++batch.transfers;
    [[maybe_unused]] const std::string level = enqueue(batch, std::move(command));
    MENSURFLOW_TRACE_DETAIL(level);
}

void Stream::copy(const VulkanBuffer& src, std::size_t src_offset, VulkanBuffer& dst,
                  std::size_t dst_offset, std::size_t bytes) {
    if (bytes == 0) {
        return;
    }
    device_.check_not_lost();
    if (src_offset + bytes > src.size() || dst_offset + bytes > dst.size()) {
        throw std::out_of_range("Vulkan: a buffer copy reaches past the end of a buffer");
    }
    MENSURFLOW_TRACE("vk::copy", device_.id());
    MENSURFLOW_TRACE_BYTES(bytes);
    std::lock_guard<std::mutex> lock(mutex_);
    Batch& batch = open_batch();
    MENSURFLOW_TRACE_DETAIL("GPU to GPU, vkCmdCopyBuffer queued in batch " +
                            std::to_string(batch.value));
    Batch::Pending command;
    command.work = Work::Transfer;
    command.uses.push_back({src.handle(), src_offset, src_offset + bytes, false});
    command.uses.push_back({dst.handle(), dst_offset, dst_offset + bytes, true});
    command.name = "gpu:copy";
    command.detail = "GPU to GPU";
    command.bytes = static_cast<std::int64_t>(bytes);
    const VkBuffer from = src.handle(), to = dst.handle();
    const VkBufferCopy region{src_offset, dst_offset, bytes};
    command.record = [from, to, region](VkCommandBuffer commands) {
        vkCmdCopyBuffer(commands, from, to, 1, &region);
    };
    src.mark_used(batch.value);
    dst.mark_used(batch.value);
    ++stats_.transfers;
    ++batch.transfers;
    [[maybe_unused]] const std::string level = enqueue(batch, std::move(command));
    MENSURFLOW_TRACE_DETAIL(level);
}

void Stream::copy_h2d(detail::Buffer& base, std::size_t offset, const void* src,
                      std::size_t bytes) {
    if (bytes == 0) {
        return;
    }
    device_.check_not_lost();
    MENSURFLOW_TRACE("vk::upload", device_.id());
    MENSURFLOW_TRACE_BYTES(bytes);
    VulkanBuffer& dst = vulkan(base);
    std::lock_guard<std::mutex> lock(mutex_);
    if (void* mapped = dst.mapped()) {
        // The host writes the memory itself, so the GPU must be done with what it holds now.
        MENSURFLOW_TRACE_DETAIL("host -> GPU, unified memory: memcpy straight into the buffer, "
                                "no GPU command");
        if (dst.last_use() > completed()) {
            MENSURFLOW_TRACE_DETAIL("first waits for batch " + std::to_string(dst.last_use()) +
                                    ", which still uses this buffer");
        }
        wait_locked(dst.last_use());
        std::memcpy(static_cast<std::byte*>(mapped) + offset, src, bytes);
        return;
    }
    // Staging: copy into host-visible memory now, let the GPU copy it over in order with the other
    // commands. The staging buffer goes back to the pool stamped with this batch, so it is not
    // reused before the GPU has read it.
    auto staging = device_.memory().acquire(MemoryKind::Upload, bytes, completed());
    std::memcpy(staging->mapped, src, bytes);
    Batch& batch = open_batch();
    const std::uint64_t value = batch.value;
    MENSURFLOW_TRACE_DETAIL("host -> GPU via staging: memcpy into an upload buffer, then "
                            "vkCmdCopyBuffer queued in batch " +
                            std::to_string(value) + " (the host does not wait)");
    Batch::Pending command;
    command.work = Work::Transfer;
    command.uses.push_back({dst.handle(), offset, offset + bytes, true});
    command.name = "gpu:upload";
    command.detail = "staging buffer -> device memory";
    command.bytes = static_cast<std::int64_t>(bytes);
    const VkBuffer from = staging->buffer.get(), to = dst.handle();
    const VkBufferCopy region{0, offset, bytes};
    command.record = [from, to, region](VkCommandBuffer commands) {
        vkCmdCopyBuffer(commands, from, to, 1, &region);
    };
    dst.mark_used(value);
    ++stats_.transfers;
    ++batch.transfers;
    [[maybe_unused]] const std::string level = enqueue(batch, std::move(command));
    MENSURFLOW_TRACE_DETAIL(level);
    device_.memory().release(std::move(staging), value, completed());
}

void Stream::copy_d2h(void* dst, const detail::Buffer& base, std::size_t offset,
                      std::size_t bytes) {
    if (bytes == 0) {
        return;
    }
    device_.check_not_lost();
    MENSURFLOW_TRACE("vk::readback", device_.id());
    MENSURFLOW_TRACE_BYTES(bytes);
    const VulkanBuffer& src = vulkan(base);
    std::lock_guard<std::mutex> lock(mutex_);
    // Reading mapped memory directly is only fast when it is HOST_CACHED. Integrated GPUs often
    // give tensors write-combined memory (fast for the GPU and for host writes), and CPU reads
    // from it are uncached: about 40 MB/s, so 64 MB took 1.7 s. Such buffers go through a GPU
    // copy into a cached readback buffer instead (a few ms), like on a discrete GPU.
    const void* mapped = src.mapped();
    if (mapped != nullptr && (src.host_cached() || !device_.memory().readback_cached())) {
        // The contract is "wait for all earlier work", not only the work on src.
        MENSURFLOW_TRACE_DETAIL("GPU -> host, unified memory: submit what is recorded, wait for "
                                "the GPU, then memcpy out of the buffer");
        submit_open();
        wait_locked(submitted_);
        std::memcpy(dst, static_cast<const std::byte*>(mapped) + offset, bytes);
        return;
    }
    if (mapped != nullptr) {
        MENSURFLOW_TRACE_DETAIL("the tensor is mapped but write-combined (uncached), so reading it "
                                "directly would crawl; copying it into cached memory first");
    }
    auto staging = device_.memory().acquire(MemoryKind::Readback, bytes, completed());
    Batch& batch = open_batch();
    const std::uint64_t value = batch.value;
    MENSURFLOW_TRACE_DETAIL("GPU -> host via staging: vkCmdCopyBuffer into a readback buffer in "
                            "batch " +
                            std::to_string(value) + ", submit, wait, then memcpy");
    Batch::Pending command;
    command.work = Work::Transfer;
    command.uses.push_back({src.handle(), offset, offset + bytes, false});
    command.name = "gpu:readback";
    command.detail = "device memory -> readback buffer";
    command.bytes = static_cast<std::int64_t>(bytes);
    const VkBuffer from = src.handle(), to = staging->buffer.get();
    const VkBufferCopy region{offset, 0, bytes};
    command.record = [from, to, region](VkCommandBuffer commands) {
        vkCmdCopyBuffer(commands, from, to, 1, &region);
    };
    ++stats_.transfers;
    ++batch.transfers;
    [[maybe_unused]] const std::string level = enqueue(batch, std::move(command));
    MENSURFLOW_TRACE_DETAIL(level);
    submit_open(); // no-op if enqueue already submitted a full batch
    wait_locked(value);
    std::memcpy(dst, staging->mapped, bytes);
    device_.memory().release(std::move(staging), value, completed());
}

// ---- GPU timestamps ------------------------------------------------------------------------------

#ifdef MENSURFLOW_ENABLE_TRACING

namespace {
constexpr std::uint32_t max_timed = 256; // commands timed per batch: two queries each
} // namespace

// MENSURFLOW_VULKAN_GPU_TIMESTAMPS=0 turns them off, to check that they do not change what they
// measure (on MoltenVK, M3 Pro, the host's waits were the same with and without them).
bool timestamps_wanted() {
    static const bool wanted = [] {
        const char* value = std::getenv("MENSURFLOW_VULKAN_GPU_TIMESTAMPS");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    return wanted;
}

int Stream::time_begin(Batch& batch) {
    if (!trace::listening() || !device_.caps().timestamps || batch.timed.size() >= max_timed ||
        !timestamps_wanted()) {
        return -1;
    }
    if (!batch.timestamps) {
        auto info = make<VkQueryPoolCreateInfo>(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = 2 * max_timed;
        VkQueryPool pool = VK_NULL_HANDLE;
        check(vkCreateQueryPool(device_.handle(), &info, nullptr, &pool), "vkCreateQueryPool");
        batch.timestamps = QueryPool(device_.handle(), pool);
    }
    if (batch.timed.empty()) {
        // Queries must be reset before they are written; once per batch, on the GPU, in order.
        vkCmdResetQueryPool(batch.commands, batch.timestamps.get(), 0, 2 * max_timed);
    }
    const auto slot = static_cast<std::uint32_t>(batch.timed.size());
    batch.timed.emplace_back();
    // After the barrier: the command can start once the earlier work it waits for is done.
    vkCmdWriteTimestamp(batch.commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, batch.timestamps.get(),
                        2 * slot);
    return static_cast<int>(slot);
}

void Stream::time_end(Batch& batch, int slot, std::string name, std::string detail,
                      std::int64_t bytes) {
    const auto index = static_cast<std::uint32_t>(slot);
    vkCmdWriteTimestamp(batch.commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                        batch.timestamps.get(), 2 * index + 1);
    batch.timed[index] = {std::move(name), std::move(detail), bytes};
}

void Stream::collect_times(Batch& batch) {
    if (batch.timed.empty()) {
        return;
    }
    const std::vector<Batch::Timed> timed = std::move(batch.timed);
    batch.timed.clear();
    // The batch has finished, but a driver may publish the results a moment after signalling the
    // timeline (MoltenVK copies them in a completion handler), so wait for them: without WAIT_BIT
    // about one batch in ten came back VK_NOT_READY on an M3 Pro and its spans were lost.
    const auto count = static_cast<std::uint32_t>(2 * timed.size());
    std::vector<std::uint64_t> ticks(count);
    if (vkGetQueryPoolResults(device_.handle(), batch.timestamps.get(), 0, count,
                              ticks.size() * sizeof(std::uint64_t), ticks.data(),
                              sizeof(std::uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
        return;
    }
    const DeviceCaps& caps = device_.caps();
    const std::uint64_t mask =
        caps.timestamp_bits >= 64 ? ~0ull : (1ull << caps.timestamp_bits) - 1;
    for (auto& t : ticks) {
        t &= mask;
    }

    // One pair of readings "GPU clock now" and "host clock now" places every tick on the host's
    // timeline: host = host_now - (gpu_now - tick) * period. Without calibrated timestamps, the
    // batch's last tick is taken as "now", which is close when collected right after a wait.
    std::uint64_t gpu_now = 0;
    std::int64_t host_now = 0;
    const bool calibrated = device_.gpu_clock_now(gpu_now, host_now);
    if (!calibrated) {
        gpu_now = *std::max_element(ticks.begin(), ticks.end());
        host_now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now().time_since_epoch())
                       .count();
    }
    const auto host_time = [&](std::uint64_t tick) {
        const double behind = static_cast<double>(static_cast<std::int64_t>(gpu_now - tick));
        return host_now - static_cast<std::int64_t>(behind * caps.timestamp_period_ns);
    };
    for (std::size_t i = 0; i < timed.size(); ++i) {
        const std::uint64_t start = ticks[2 * i], end = ticks[2 * i + 1];
        if (start == 0 || end < start) {
            continue; // not written
        }
        trace::Event event{};
        event.name = timed[i].name.c_str();
        event.device = device_.id();
        event.dtype = DType::F32;
        event.start_ns = host_time(start);
        event.end_ns = host_time(end);
        event.detail = timed[i].detail + " · batch " + std::to_string(batch.value) +
                       (calibrated ? "" : " · placed approximately (no calibrated timestamps)");
        event.bytes = timed[i].bytes;
        event.lane = gpu_lane_.c_str();
        trace::emit(event);
    }
}

void Stream::collect_finished() {
    const std::uint64_t done = completed();
    for (auto& batch : batches_) {
        if (!batch->timed.empty() && batch->value <= done) {
            collect_times(*batch);
        }
    }
}

#else

int Stream::time_begin(Batch&) { return -1; }

void Stream::time_end(Batch&, int, std::string, std::string, std::int64_t) {}

void Stream::collect_times(Batch&) {}

void Stream::collect_finished() {}

#endif

} // namespace mensurflow::vk
