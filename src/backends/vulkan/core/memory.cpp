// Allocation, pooling and deferred release of Vulkan memory (see memory.hpp).
#include "backends/vulkan/core/memory.hpp"

#include "backends/vulkan/core/device.hpp"
#include "backends/vulkan/core/stream.hpp"
#include "mensurflow/trace.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>

namespace mensurflow::vk {

namespace {

constexpr VkDeviceSize KiB = 1024, MiB = 1024 * KiB;

// Cached bytes kept beyond what is in use; above this, released allocations the GPU has finished
// with are freed instead of cached.
constexpr std::size_t max_cached_bytes = 1024 * MiB;

constexpr VkMemoryPropertyFlags device_local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
constexpr VkMemoryPropertyFlags host_visible =
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

} // namespace

std::string format_bytes(std::uint64_t bytes) {
    char text[32];
    if (bytes < 1024) {
        std::snprintf(text, sizeof text, "%llu B", static_cast<unsigned long long>(bytes));
    } else if (bytes < MiB) {
        std::snprintf(text, sizeof text, "%.1f KiB", static_cast<double>(bytes) / KiB);
    } else {
        std::snprintf(text, sizeof text, "%.2f MiB", static_cast<double>(bytes) / MiB);
    }
    return text;
}

VkDeviceSize bucket_size(VkDeviceSize bytes) {
    if (bytes <= MiB) {
        VkDeviceSize size = 256;
        while (size < bytes) {
            size *= 2;
        }
        return size;
    }
    return (bytes + 2 * MiB - 1) / (2 * MiB) * (2 * MiB);
}

MemoryPool::MemoryPool(VkDevice device, const VkPhysicalDeviceMemoryProperties& properties,
                       bool unified)
    : device_(device), properties_(properties), unified_(unified) {
    // Whether tensor storage can be mapped: find the type it would use for any buffer.
    // MENSURFLOW_VULKAN_STAGING=1 keeps it unmapped even on unified memory, so uploads and
    // readbacks take the discrete-GPU path (staging buffers and transfer commands); the tests use
    // it to run that path on any machine.
    const char* staging = std::getenv("MENSURFLOW_VULKAN_STAGING");
    const bool force_staging = staging != nullptr && staging[0] != '\0' && staging[0] != '0';
    if (unified_ && !force_staging) {
        for (std::uint32_t i = 0; i < properties_.memoryTypeCount; ++i) {
            const auto flags = properties_.memoryTypes[i].propertyFlags;
            if ((flags & (device_local | host_visible)) == (device_local | host_visible)) {
                device_mapped_ = true;
            }
        }
    }
    for (std::uint32_t i = 0; i < properties_.memoryTypeCount; ++i) {
        const auto flags = properties_.memoryTypes[i].propertyFlags;
        const auto cached = host_visible | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        if ((flags & cached) == cached) {
            readback_cached_ = true;
        }
    }
}

MemoryPool::~MemoryPool() {
    // The device has waited for the GPU before destroying the pool, so everything can go.
    trim(std::numeric_limits<std::uint64_t>::max());
}

std::uint32_t MemoryPool::memory_type(MemoryKind kind, std::uint32_t allowed_types) const {
    // Preferred property sets first, then fallbacks.
    VkMemoryPropertyFlags wanted[3] = {0, 0, 0};
    switch (kind) {
    case MemoryKind::Device:
        if (device_mapped_) {
            wanted[0] = device_local | host_visible;
        }
        wanted[1] = device_local;
        break;
    case MemoryKind::Upload:
        wanted[0] = host_visible;
        break;
    case MemoryKind::Readback:
        wanted[0] = host_visible | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        wanted[1] = host_visible;
        break;
    }
    for (VkMemoryPropertyFlags flags : wanted) {
        if (flags == 0) {
            continue;
        }
        for (std::uint32_t i = 0; i < properties_.memoryTypeCount; ++i) {
            if ((allowed_types & (1u << i)) &&
                (properties_.memoryTypes[i].propertyFlags & flags) == flags) {
                return i;
            }
        }
    }
    if (kind == MemoryKind::Device && allowed_types != 0) {
        for (std::uint32_t i = 0; i < properties_.memoryTypeCount; ++i) {
            if (allowed_types & (1u << i)) {
                return i; // a device with no device-local type (some software renderers)
            }
        }
    }
    throw std::runtime_error("Vulkan: no suitable memory type for a buffer");
}

std::unique_ptr<Allocation> MemoryPool::create(MemoryKind kind, VkDeviceSize size) {
    auto allocation = std::make_unique<Allocation>();
    allocation->kind = kind;
    allocation->size = size;

    auto info = make<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
    info.size = size;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buffer = VK_NULL_HANDLE;
    check(vkCreateBuffer(device_, &info, nullptr, &buffer), "vkCreateBuffer");
    BufferHandle owned_buffer(device_, buffer);

    VkMemoryRequirements requirements;
    vkGetBufferMemoryRequirements(device_, buffer, &requirements);
    const std::uint32_t type = memory_type(kind, requirements.memoryTypeBits);

    auto allocate = make<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = type;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    const VkResult result = vkAllocateMemory(device_, &allocate, nullptr, &memory);
    if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY) {
        throw std::bad_alloc();
    }
    check(result, "vkAllocateMemory");
    allocation->memory = DeviceMemory(device_, memory);
    check(vkBindBufferMemory(device_, buffer, memory, 0), "vkBindBufferMemory");
    allocation->buffer = std::move(owned_buffer);

    // MENSURFLOW_VULKAN_UNCACHED=1 treats tensor memory as write-combined even when it is cached
    // (as on Apple silicon), so the tests can run the integrated-GPU readback path on any machine.
    static const bool force_uncached = [] {
        const char* v = std::getenv("MENSURFLOW_VULKAN_UNCACHED");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    allocation->host_cached =
        (properties_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0 &&
        !(force_uncached && kind == MemoryKind::Device);
    if (properties_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        check(vkMapMemory(device_, memory, 0, VK_WHOLE_SIZE, 0, &allocation->mapped),
              "vkMapMemory");
    }
    return allocation;
}

std::unique_ptr<Allocation> MemoryPool::acquire(MemoryKind kind, VkDeviceSize bytes,
                                                std::uint64_t completed, std::uint64_t recording) {
    const VkDeviceSize size = bucket_size(bytes);
    const auto take = [&](auto it) {
        auto allocation = std::move(it->second);
        allocation->from_cache = true;
        cache_.erase(it);
        cached_bytes_ -= size;
        ++live_;
        return allocation;
    };
    const auto in_open_batch = [&](const Allocation& a) {
        return recording != 0 && a.last_use >= recording;
    };
    bool renaming = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto [first, last] = cache_.equal_range({kind, size});
        auto pick = last, open_pick = last;
        for (auto it = first; it != last; ++it) {
            if (it->second->last_use <= completed) {
                pick = it; // finished: nobody waits
                break;
            }
            if (kind != MemoryKind::Device) {
                continue;
            }
            // Still in use, but stream order makes reuse safe (see the top of memory.hpp). Memory
            // of the batch being recorded comes last: reusing it orders the new owner's work after
            // the old owner's.
            if (in_open_batch(*it->second)) {
                if (open_pick == last) {
                    open_pick = it;
                }
            } else if (pick == last) {
                pick = it;
            }
        }
        if (pick != last) {
            return take(pick);
        }
        // Renaming is bounded like Tomasulo's physical registers: at most rename_buffers
        // allocations per bucket. Past that (or for large buffers) reuse, and let the stream order
        // the new owner's work after the old owner's.
        if (open_pick != last && (size > rename_limit || bucket_count_[{kind, size}] >= rename_buffers)) {
            return take(open_pick);
        }
        renaming = open_pick != last;
    }
    std::unique_ptr<Allocation> allocation;
    try {
        allocation = create(kind, size);
    } catch (const std::bad_alloc&) {
        if (renaming) {
            // Out of memory: give up the parallelism, reuse the open batch's buffer.
            std::lock_guard<std::mutex> lock(mutex_);
            auto [first, last] = cache_.equal_range({kind, size});
            if (first != last) {
                return take(first);
            }
        }
        trim(completed); // give cached memory back to the driver and try once more
        allocation = create(kind, size);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    ++live_;
    ++vk_allocations_;
    ++bucket_count_[{kind, size}];
    renamed_ += renaming;
    return allocation;
}

void MemoryPool::release(std::unique_ptr<Allocation> allocation, std::uint64_t ready_after,
                         std::uint64_t completed) {
    if (!allocation) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    --live_;
    cached_bytes_ += allocation->size;
    allocation->last_use = std::max(allocation->last_use, ready_after);
    const auto key = std::make_pair(allocation->kind, allocation->size);
    cache_.emplace(key, std::move(allocation));
    if (cached_bytes_ > max_cached_bytes) {
        trim_locked(completed, true);
    }
}

void MemoryPool::trim(std::uint64_t completed) {
    std::lock_guard<std::mutex> lock(mutex_);
    trim_locked(completed, false);
}

// Frees cached allocations the GPU has finished with: all of them, or (only_excess) just enough to
// bring the cache under its limit. Unmapping and freeing happen in the Allocation's destructors.
void MemoryPool::trim_locked(std::uint64_t completed, bool only_excess) {
    for (auto it = cache_.begin(); it != cache_.end();) {
        if (only_excess && cached_bytes_ <= max_cached_bytes) {
            break;
        }
        if (it->second->last_use <= completed) {
            cached_bytes_ -= it->second->size;
            --vk_allocations_;
            --bucket_count_[it->first];
            it = cache_.erase(it);
        } else {
            ++it;
        }
    }
}

MemoryPool::Stats MemoryPool::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return {live_, cache_.size(), cached_bytes_, vk_allocations_, renamed_};
}

VulkanBuffer::VulkanBuffer(Device& device, std::size_t bytes) : device_(&device), size_(bytes) {
    if (bytes == 0) {
        return;
    }
    MENSURFLOW_TRACE("vk::allocate", device.id());
    MENSURFLOW_TRACE_BYTES(bytes);
    const std::uint64_t completed = device.stream().completed();
    allocation_ =
        device.memory().acquire(MemoryKind::Device, bytes, completed, device.stream().recording());
    last_use_ = allocation_->last_use; // GPU work of a previous owner may still be queued
    device.memory().tensors().acquired(bytes, allocation_->from_cache);
    MENSURFLOW_TRACE_DETAIL(
        (allocation_->from_cache ? "reused from the pool" : "new VkDeviceMemory") +
        std::string(", bucket ") + format_bytes(allocation_->size) +
        (allocation_->mapped == nullptr
             ? ", device-local (uploads go through staging)"
             : allocation_->host_cached
                   ? ", host-mapped and cached (unified memory: uploads and readbacks are memcpy)"
                   : ", host-mapped, write-combined (uploads are memcpy; readbacks copy on the GPU "
                     "into cached memory first)"));
    if (allocation_->last_use > completed) {
        MENSURFLOW_TRACE_DETAIL("the previous owner's GPU work (batch " +
                                std::to_string(allocation_->last_use) +
                                ") is still queued; stream order keeps it first");
    }
}

VulkanBuffer::~VulkanBuffer() {
    if (!allocation_) {
        return;
    }
    MENSURFLOW_TRACE("vk::release", device_->id());
    MENSURFLOW_TRACE_BYTES(size_);
    const std::uint64_t completed = device_->stream().completed();
    MENSURFLOW_TRACE_DETAIL(last_use() > completed
                                ? "back to the pool; the GPU still uses it until batch " +
                                      std::to_string(last_use())
                                : std::string("back to the pool; the GPU is done with it"));
    device_->memory().tensors().released(size_);
    device_->memory().release(std::move(allocation_), last_use(), completed);
}

void* VulkanBuffer::native() const {
    return allocation_ ? reinterpret_cast<void*>(allocation_->buffer.get()) : nullptr;
}

} // namespace mensurflow::vk
