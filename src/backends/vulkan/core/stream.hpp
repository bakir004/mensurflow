// The Vulkan stream: records GPU work into command buffers, submits them, and tracks completion.
//
// Batches. Submitting a command buffer and waiting for it costs tens of microseconds, more than a
// small kernel takes. So the stream records many commands (dispatches and copies) into one command
// buffer, the open *batch*, and submits it only when
//   - the host needs a result (copy_d2h, synchronize, or a host write to memory the batch uses),
//   - the batch is full (it has used all its descriptor sets).
// A kernel launch therefore returns as soon as its commands are recorded.
//
// Timeline. Every batch gets the next value of a counter, 1, 2, 3, ..., and its submission signals
// a timeline semaphore to that value when the GPU finishes it. "Is batch 7 done?" is then
// "has the semaphore reached 7?", and the same number tells the memory pool when a released buffer
// may be reused (memory.hpp) and when a batch's command buffer and descriptor pool may be recorded
// again.
//
// Barriers. Each command waits for every earlier command to finish its memory writes (a global
// memory barrier between compute and transfer stages). That is always correct and costs little
// next to a dispatch; a finer version would track which buffers each command touches. The end of
// each batch makes the GPU's writes visible to the host, so after waiting on the timeline the host
// can read mapped memory directly.
#pragma once

#include "backends/backend.hpp"
#include "backends/vulkan/core/handle.hpp"
#include "backends/vulkan/core/pipeline.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace mensurflow::vk {

class Device;
class VulkanBuffer;

// How a kernel uses one of its buffers. The stream records the buffer's use either way; the
// access is kept for finer barriers later and for readable kernel code.
enum class Access { Read, Write, ReadWrite };

struct Binding {
    VulkanBuffer* buffer;
    Access access;
};

// Number of workgroups along each axis.
struct Grid {
    std::uint32_t x = 1, y = 1, z = 1;
};

// One dispatch, as the kernel helpers in kernel.hpp describe it.
struct LaunchDesc {
    const ShaderCode* shader = nullptr;
    Grid grid;
    const Binding* bindings = nullptr;
    std::uint32_t binding_count = 0;
    const void* push = nullptr;
    std::uint32_t push_bytes = 0;
    const std::uint32_t* specialization = nullptr;
    std::uint32_t specialization_count = 0;
};

class Stream final : public detail::Stream {
  public:
    explicit Stream(Device& device);
    ~Stream() override;
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    // ---- detail::Stream: what Tensor and Storage use -------------------------------------------

    // Unified memory: waits for the GPU work that uses dst, then memcpy. Otherwise: memcpy into a
    // staging buffer and record a copy; it runs before any later command, so it needs no wait.
    void copy_h2d(detail::Buffer& dst, std::size_t offset, const void* src,
                  std::size_t bytes) override;

    // Waits for all queued work, then memcpy from the mapped buffer or through a readback buffer.
    void copy_d2h(void* dst, const detail::Buffer& src, std::size_t offset,
                  std::size_t bytes) override;

    void synchronize() override;

    // ---- what kernels use (through kernel.hpp) -------------------------------------------------

    // Records one dispatch: finds or compiles the pipeline, allocates and writes a descriptor set
    // binding each buffer of the launch in order, pushes the constants, and dispatches the grid.
    void launch(const LaunchDesc& launch);

    // Records dst[offset, offset + bytes) = 0. bytes and offset must be multiples of 4.
    void fill_zero(VulkanBuffer& dst, std::size_t offset, std::size_t bytes);

    // ---- timeline -------------------------------------------------------------------------------

    // Submits the open batch, if any. Returns the value the GPU signals when everything recorded
    // so far has finished.
    std::uint64_t flush();

    // Blocks until the timeline reaches `value`, submitting the open batch first if it is part of
    // what has to finish.
    void wait(std::uint64_t value);

    // The last value the GPU has signalled: every batch up to it has finished.
    std::uint64_t completed() const;

    Device& device() const { return device_; }

    struct Stats {
        std::uint64_t dispatches = 0;
        std::uint64_t submits = 0;
        std::uint64_t waits = 0;
    };

    Stats stats() const;

  private:
    // One command buffer plus the descriptor sets its dispatches use. Reused once the GPU has
    // finished it (its value <= completed()).
    struct Batch {
        VkCommandBuffer commands = VK_NULL_HANDLE;
        DescriptorPool descriptors;
        std::uint32_t sets_used = 0;
        std::uint64_t value = 0;
    };

    Batch& open_batch();
    void submit_open();
    void wait_locked(std::uint64_t value);
    void barrier(VkCommandBuffer commands);
    VkDescriptorSet allocate_set(VkDescriptorSetLayout layout);

    Device& device_;
    CommandPool command_pool_;
    Semaphore timeline_;
    std::vector<std::unique_ptr<Batch>> batches_;
    Batch* open_ = nullptr;
    std::uint64_t next_value_ = 1;
    std::uint64_t submitted_ = 0; // the value of the last submitted batch
    Stats stats_;
    mutable std::mutex mutex_;
};

} // namespace mensurflow::vk
