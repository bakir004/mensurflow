// Device memory for the Vulkan backend: raw allocations, a caching pool, and the Buffer that a
// Tensor's Storage holds.
//
// Three ideas:
//   1. One Allocation = one VkBuffer bound to its own VkDeviceMemory, of a size rounded up to a
//      bucket. Host-visible memory stays mapped for its whole life.
//   2. Allocating Vulkan memory is slow (and drivers cap the number of allocations), so freed
//      allocations go back to a pool and are handed out again for the same bucket.
//   3. The GPU may still be using memory the host has already let go of (a Tensor freed right
//      after the op that reads it was queued). Every allocation therefore carries `last_use`, the
//      timeline value of the last batch of GPU work that used it (PyTorch's record_stream idea):
//        - tensor memory is reused right away, without waiting: the stream orders the new owner's
//          commands after the old owner's (a dependency on the same buffer, see stream.hpp). last_use
//          moves to the new owner, so a host write into it still waits.
//        - but memory the batch being recorded still uses is reused last (renaming, as in
//          Tomasulo's algorithm): reusing it would make the new owner's commands wait for the old
//          owner's (a WAR or WAW hazard) and serialize work that could run in parallel. Another
//          cached allocation or a new one is taken instead, for buffers up to rename_limit bytes
//          and while the bucket holds fewer than rename_buffers allocations; past that, or when the
//          device is out of memory, the buffer is reused and the commands are ordered.
//        - staging memory, which the host writes and reads directly, is reused only once the
//          timeline has passed last_use.
//        - memory goes back to the driver only once the timeline has passed last_use.
#pragma once

#include "backends/backend.hpp"
#include "backends/memory_counters.hpp"
#include "backends/vulkan/core/handle.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace mensurflow::vk {

class Device;

// What an allocation is for, which decides the memory type it lives in.
enum class MemoryKind {
    Device,   // tensor storage: device-local (and host-visible on unified-memory GPUs)
    Upload,   // staging for host -> device: host-visible, write-combined is fine
    Readback, // staging for device -> host: host-visible, cached when the device offers it
};

struct Allocation {
    MemoryKind kind = MemoryKind::Device;
    VkDeviceSize size = 0; // the bucket size, at least what was asked for
    DeviceMemory memory;   // declared before buffer: the buffer is destroyed first
    BufferHandle buffer;
    void* mapped = nullptr;     // host address of byte 0, or null for device-only memory
    bool host_cached = false;   // mapped through the CPU caches; false means write-combined
                                // (uncached): fast for host writes, very slow for host reads
    std::uint64_t last_use = 0; // the last batch that used it (set when it is released)
    bool from_cache = false;    // set by acquire: handed out again rather than newly allocated
};

class MemoryPool {
  public:
    // unified: the device's memory is also the host's (integrated GPUs, Apple silicon), so tensor
    // storage is allocated host-visible and copies to and from it are memcpy.
    // MENSURFLOW_VULKAN_STAGING=1 turns that off (see memory.cpp).
    MemoryPool(VkDevice device, const VkPhysicalDeviceMemoryProperties& properties, bool unified);
    ~MemoryPool();
    MemoryPool(const MemoryPool&) = delete;
    MemoryPool& operator=(const MemoryPool&) = delete;

    // An allocation of at least `bytes` bytes, from the cache when possible: tensor memory even if
    // the GPU still uses it (its last_use tells the new owner), staging memory only once the GPU
    // has finished with it (last_use <= `completed`). Throws std::bad_alloc when the device is out
    // of memory even after the cache was emptied.
    // `recording` is the value of the batch the stream is recording (0: none); tensor memory it
    // uses is renamed rather than reused when possible (see the top of this file).
    std::unique_ptr<Allocation> acquire(MemoryKind kind, VkDeviceSize bytes,
                                        std::uint64_t completed, std::uint64_t recording = 0);

    // Allocations up to this size are renamed instead of reused within a batch, while their bucket
    // holds fewer than rename_buffers allocations.
    static constexpr VkDeviceSize rename_limit = VkDeviceSize(64) << 20;
    static constexpr std::size_t rename_buffers = 8;

    // Takes an allocation back; `ready_after` is the last batch that used it (see above).
    // `completed` is the timeline's value now: when the cache holds more than its limit, cached
    // allocations the GPU has finished with are freed.
    void release(std::unique_ptr<Allocation> allocation, std::uint64_t ready_after,
                 std::uint64_t completed);

    // Frees every cached allocation the GPU has finished with (all of them when `completed` is
    // UINT64_MAX, which the device uses once its queue is idle).
    void trim(std::uint64_t completed);

    bool device_memory_mapped() const { return device_mapped_; }

    // Whether readback staging memory is HOST_CACHED. If it is not, copying an uncached tensor
    // into it first gains nothing, so readbacks memcpy straight out of the tensor instead.
    bool readback_cached() const { return readback_cached_; }

    struct Stats {
        std::size_t live_allocations = 0;   // handed out and not yet released
        std::size_t cached_allocations = 0; // in the pool
        std::size_t cached_bytes = 0;
        std::size_t vk_allocations = 0; // VkDeviceMemory objects that exist now
        std::size_t renamed = 0; // acquires that avoided memory the open batch still uses
    };

    Stats stats() const;

    // Tensor buffers (MemoryKind::Device through VulkanBuffer) for mensurflow::memory_stats.
    detail::MemoryCounters& tensors() { return tensors_; }
    const detail::MemoryCounters& tensors() const { return tensors_; }

  private:
    std::unique_ptr<Allocation> create(MemoryKind kind, VkDeviceSize size);
    std::uint32_t memory_type(MemoryKind kind, std::uint32_t allowed_types) const;
    void trim_locked(std::uint64_t completed, bool only_excess);

    VkDevice device_;
    VkPhysicalDeviceMemoryProperties properties_;
    bool unified_;
    bool device_mapped_ = false;
    bool readback_cached_ = false;
    detail::MemoryCounters tensors_;

    mutable std::mutex mutex_;
    std::multimap<std::pair<MemoryKind, VkDeviceSize>, std::unique_ptr<Allocation>> cache_;
    std::size_t cached_bytes_ = 0;
    std::size_t live_ = 0;
    std::size_t vk_allocations_ = 0;
    std::size_t renamed_ = 0;
    std::map<std::pair<MemoryKind, VkDeviceSize>, std::size_t> bucket_count_; // allocations that exist
};

// Rounds a request up to its bucket: powers of two up to 1 MiB (at least 256 bytes), then
// multiples of 2 MiB. Wastes at most half for small buffers and 2 MiB for large ones.
VkDeviceSize bucket_size(VkDeviceSize bytes);

// "512 B", "12.0 KiB", "4.00 MiB": byte counts in trace details.
std::string format_bytes(std::uint64_t bytes);

// The Buffer behind a Tensor on a Vulkan device.
//
// native() is the VkBuffer. host_ptr() is always null, even on unified memory where the bytes are
// mapped: Tensor reads host_ptr() without waiting for the GPU, so the mapped address is only
// used inside the stream's copies, after they have waited for the work that touches the buffer.
class VulkanBuffer final : public detail::Buffer {
  public:
    VulkanBuffer(Device& device, std::size_t bytes);
    ~VulkanBuffer() override;

    std::size_t size() const override { return size_; }

    void* native() const override;

    VkBuffer handle() const { return allocation_ ? allocation_->buffer.get() : VK_NULL_HANDLE; }

    VkDeviceSize capacity() const { return allocation_ ? allocation_->size : 0; }

    void* mapped() const { return allocation_ ? allocation_->mapped : nullptr; }

    // Whether host reads of mapped() go through the CPU caches (see Allocation::host_cached).
    bool host_cached() const { return allocation_ != nullptr && allocation_->host_cached; }

    Device& device() const { return *device_; }

    // The timeline value of the last batch that reads or writes this buffer (0: none yet). The
    // stream sets it whenever it records a command that uses the buffer.
    std::uint64_t last_use() const { return last_use_.load(std::memory_order_acquire); }

    // Const: reading a buffer on the GPU (a copy's source) still extends how long it must live.
    void mark_used(std::uint64_t value) const { last_use_.store(value, std::memory_order_release); }

  private:
    Device* device_;
    std::size_t size_;
    std::unique_ptr<Allocation> allocation_; // null when size_ == 0
    mutable std::atomic<std::uint64_t> last_use_{0};
};

} // namespace mensurflow::vk
