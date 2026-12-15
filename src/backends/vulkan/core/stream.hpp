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
// Completion handles. flush() returns a Completion: the timeline value of what was submitted, with
// ready() (never blocks) and wait() (blocks). The host keeps working after flush() and waits or
// reads back only when it needs the result.
//
// Synchronization. The stream records two kinds of GPU work: compute (dispatches) and transfer
// (buffer copies, fills, staging uploads and readbacks). Before each command it records a memory
// barrier from the kind of the previous command to the kind of this one, with exactly those
// pipeline stages and access types:
//
//     transfer -> compute    TRANSFER / TRANSFER_WRITE     ->  COMPUTE_SHADER / SHADER_READ|WRITE
//     compute  -> compute    COMPUTE_SHADER / SHADER_WRITE ->  COMPUTE_SHADER / SHADER_READ|WRITE
//     compute  -> transfer   COMPUTE_SHADER / SHADER_WRITE ->  TRANSFER / TRANSFER_READ|WRITE
//     transfer -> transfer   TRANSFER / TRANSFER_WRITE     ->  TRANSFER / TRANSFER_READ|WRITE
//
// The previous command may sit in an earlier batch: a barrier covers everything submitted to the
// queue before it. Every command thus waits for the writes of the one before it, which orders the
// whole stream (it does not track which buffers each command touches, so independent dispatches
// are serialized too). The end of each batch makes the GPU's writes visible to the host, so after
// waiting on the timeline the host reads mapped memory directly. Host writes into mapped memory
// first wait for the GPU work that uses the buffer, and vkQueueSubmit makes them visible to the
// GPU work submitted after them.
//
// GPU timestamps (tracing builds only). While a trace collector is listening, every command is
// bracketed by two vkCmdWriteTimestamp writes into the batch's query pool. Once the batch has
// finished, the stream reads them, converts GPU ticks to the host clock with one calibrated
// reading, and emits a "gpu:<name>" span per command on the lane "GPU vulkan:<i>". Those spans
// are the time the GPU spent, as opposed to the host spans, which only show recording and waiting.
#pragma once

#include "backends/backend.hpp"
#include "backends/vulkan/core/handle.hpp"
#include "backends/vulkan/core/pipeline.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace mensurflow::vk {

class Device;
class VulkanBuffer;

// How a kernel uses one of its buffers. The stream records the buffer's use either way; the
// access is kept for finer barriers later and for readable kernel code.
enum class Access { Read, Write, ReadWrite };

// The two kinds of GPU work the stream orders against each other (see the top of this file).
enum class Work { None, Compute, Transfer };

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

class Stream;

// Marks a point on a stream's timeline: done once the GPU has finished every command recorded on
// the stream before it was made. Cheap to copy; must not outlive its stream. A default-constructed
// Completion is always ready.
class Completion {
  public:
    Completion() = default;

    Completion(Stream& stream, std::uint64_t value) : stream_(&stream), value_(value) {}

    // Whether the GPU has finished. Never blocks.
    bool ready() const;

    // Blocks until the GPU has finished (submitting the work first, if it is still only recorded).
    void wait() const;

    std::uint64_t value() const { return value_; }

  private:
    Stream* stream_ = nullptr;
    std::uint64_t value_ = 0;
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

    // Records dst[offset, offset + bytes) = 0. bytes and offset must be multiples of 4. Transfer.
    void fill_zero(VulkanBuffer& dst, std::size_t offset, std::size_t bytes);

    // Records a GPU-side copy dst[dst_offset ..] = src[src_offset ..] of `bytes` bytes. Transfer.
    void copy(const VulkanBuffer& src, std::size_t src_offset, VulkanBuffer& dst,
              std::size_t dst_offset, std::size_t bytes);

    // ---- timeline -------------------------------------------------------------------------------

    // Submits the open batch, if any, and returns at once. The Completion is done when everything
    // recorded so far has finished.
    Completion flush();

    // Blocks until the timeline reaches `value`, submitting the open batch first if it is part of
    // what has to finish.
    void wait(std::uint64_t value);

    // The last value the GPU has signalled: every batch up to it has finished.
    std::uint64_t completed() const;

    Device& device() const { return device_; }

    struct Stats {
        std::uint64_t dispatches = 0; // compute commands recorded
        std::uint64_t transfers = 0;  // transfer commands recorded (copies, fills, staging)
        std::uint64_t submits = 0;    // vkQueueSubmit calls
        std::uint64_t waits = 0;      // host waits that blocked on the GPU
        // Barriers recorded, by the kind of work before and after them.
        std::uint64_t transfer_to_compute = 0;
        std::uint64_t compute_to_compute = 0;
        std::uint64_t compute_to_transfer = 0;
        std::uint64_t transfer_to_transfer = 0;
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
        std::uint32_t dispatches = 0; // commands recorded into it, for trace details
        std::uint32_t transfers = 0;

        // GPU timestamps of the timed commands: command i wrote queries 2i (start), 2i + 1 (end).
        struct Timed {
            std::string name;
            std::string detail;
            std::int64_t bytes = -1;
        };

        QueryPool timestamps; // created on first use, only while tracing
        std::vector<Timed> timed;
    };

    Batch& open_batch();
    void submit_open();
    void wait_locked(std::uint64_t value);
    // Orders the next command, of kind `next`, after the previous one (see the top of this file).
    // Returns the barrier's name for trace details, e.g. "transfer -> compute".
    const char* barrier(VkCommandBuffer commands, Work next);
    VkDescriptorSet allocate_set(VkDescriptorSetLayout layout);

    // GPU timestamps (see the top of this file). time_begin returns the command's slot, or -1 when
    // nothing is timed (no tracing, no collector, no timestamp support, or the batch is full);
    // time_end is then skipped. collect_times turns a finished batch's slots into trace spans.
    int time_begin(Batch& batch);
    void time_end(Batch& batch, int slot, std::string name, std::string detail, std::int64_t bytes);
    void collect_times(Batch& batch);
    void collect_finished(); // collect_times for every batch the GPU has finished

    Device& device_;
    CommandPool command_pool_;
    Semaphore timeline_;
    std::vector<std::unique_ptr<Batch>> batches_;
    Batch* open_ = nullptr;
    std::uint64_t next_value_ = 1;
    std::uint64_t submitted_ = 0; // the value of the last submitted batch
    Work last_work_ = Work::None; // the kind of the last recorded command, in any batch
    std::string gpu_lane_;        // "GPU vulkan:<i>": the trace row of GPU timestamp spans
    Stats stats_;
    mutable std::mutex mutex_;
};

} // namespace mensurflow::vk
