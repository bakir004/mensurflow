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
// Synchronization: dependency levels instead of a barrier per command. A command is not written
// into the command buffer when a kernel launches it; it waits in the open batch with the byte ranges
// of the buffers it reads and writes (whole buffers for dispatches, since a shader may touch any of
// its bound buffer; exact ranges for copies and fills). Its *level* is
//
//     level(c) = 1 + max level of the earlier commands of the batch that c conflicts with   (0 if none)
//
// where c conflicts with an earlier command e on an overlapping range if
//     RAW  c reads what e writes,   WAR  c writes what e reads,   WAW  both write it.
// When the batch is submitted the commands are recorded level by level, in program order within a
// level, with one pipeline barrier between consecutive levels. Commands of one level have no
// barrier between them, so the GPU may run them at the same time. The barrier count is
// (levels - 1) = (the longest dependency chain - 1), which no placement can beat; reordering
// independent work across the program order (A, A', B, B' becomes {A, B} | {A', B'}) is what the
// deferred recording buys over placing barriers as commands arrive. docs/plan/SCHEDULING.md has the
// contract.
//
// Every barrier is a full compute|transfer -> compute|transfer memory barrier (shader and transfer
// writes made available and visible to shader and transfer reads and writes), so dependency chains
// over several levels hold whatever the kinds of work. The first level of a batch gets one more
// barrier when the stream recorded anything before (an earlier batch may still be running).
//
// GpuSchedule::Serial (set_gpu_schedule, or MENSURFLOW_VULKAN_SCHEDULE=serial) gives each command
// its own level: the older barrier before every command, kept to compare against and to rule the
// scheduler out when debugging. It can change between commands; both orders are correct.
//
// The end of each batch makes the GPU's writes visible to the host, so after waiting on the
// timeline the host reads mapped memory directly. Host writes into mapped memory first wait for the
// GPU work that uses the buffer (submitting the open batch if it holds such work), and
// vkQueueSubmit makes them visible to the GPU work submitted after them.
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

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace mensurflow::vk {

class Device;
class VulkanBuffer;

// How a kernel uses one of its buffers: the scheduler orders a command after the earlier ones whose
// writes it reads (Read), or whose reads or writes it overwrites (Write, ReadWrite). A wrong access
// here is a data race, so a kernel that both reads and writes a buffer must say ReadWrite.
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

// Whether mensurflow::gpu_schedule() is Serial: a barrier before every command.
bool serial_schedule_forced();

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

    StreamStats counters() const override;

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

    // The value of the batch being recorded, 0 when none is open. The memory pool avoids handing
    // out memory this batch still uses (renaming, see memory.hpp).
    std::uint64_t recording() const { return recording_.load(std::memory_order_relaxed); }

    Device& device() const { return device_; }

    struct Stats {
        std::uint64_t dispatches = 0; // compute commands recorded
        std::uint64_t transfers = 0;  // transfer commands recorded (copies, fills, staging)
        std::uint64_t submits = 0;    // vkQueueSubmit calls
        std::uint64_t waits = 0;      // host waits that blocked on the GPU
        std::uint64_t barriers = 0;   // pipeline barriers between commands (not the end-of-batch one)
        // Barriers a barrier-per-command stream would have recorded and the levels made unneeded.
        std::uint64_t barriers_saved = 0;
        std::uint64_t levels = 0; // dependency levels recorded, over all batches
        // Barriers recorded, by the kinds of work on either side (a barrier between mixed levels
        // counts once for each pair of kinds present).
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

        // Commands waiting to be recorded (see the top of this file).
        struct Use {
            VkBuffer buffer;
            std::size_t begin, end; // byte range
            bool write;
        };
        struct Pending {
            Work work;
            std::uint32_t level;
            std::vector<Use> uses;
            std::function<void(VkCommandBuffer)> record;
            std::string name, detail; // for the GPU timestamp span
            std::int64_t bytes = -1;
        };
        std::vector<Pending> pending;
        std::uint32_t levels = 0; // 1 + the highest level in `pending`
    };

    Batch& open_batch();
    void submit_open();
    void wait_locked(std::uint64_t value);
    // Queues a command in the open batch at its dependency level (see the top of this file) and
    // returns a trace detail such as "level 2 (after a RAW on buffer 0x..)".
    std::string enqueue(Batch& batch, Batch::Pending command);
    // Records the batch's pending commands level by level with barriers between the levels.
    void record_pending(Batch& batch);
    // One full GPU -> GPU memory barrier; the flags say which kinds of work it separates (stats).
    void barrier(VkCommandBuffer commands, bool compute_before, bool transfer_before,
                 bool compute_after, bool transfer_after);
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
    std::atomic<std::uint64_t> recording_{0}; // open_->value, readable without the mutex
    std::uint64_t next_value_ = 1;
    std::uint64_t submitted_ = 0; // the value of the last submitted batch
    // The kinds of work in the last recorded level, in any batch (None: nothing recorded yet).
    bool recorded_before_ = false, last_compute_ = false, last_transfer_ = false;
    std::string gpu_lane_;        // "GPU vulkan:<i>": the trace row of GPU timestamp spans
    Stats stats_;
    mutable std::mutex mutex_;
};

} // namespace mensurflow::vk
