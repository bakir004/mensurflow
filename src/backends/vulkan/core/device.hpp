// The Vulkan instance (one per process) and devices (one per usable GPU).
//
// Ownership, in creation order (each object outlives the ones below it):
//
//   Instance                       VkInstance, the validation messenger, the list of usable GPUs
//    └─ Device                     VkDevice and its compute queue
//        ├─ MemoryPool             VkBuffer + VkDeviceMemory allocations, cached by size
//        ├─ PipelineRegistry       shader modules and compute pipelines, compiled on first use
//        └─ Stream                 command buffers, descriptor pools, the timeline semaphore
//
// Device declares its members in that order, so C++ destroys them in reverse: the stream first
// (after waiting for the GPU), the VkDevice last.
#pragma once

#include "backends/vulkan/core/handle.hpp"
#include "backends/vulkan/core/memory.hpp"
#include "backends/vulkan/core/pipeline.hpp"
#include "backends/vulkan/core/stream.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace mensurflow::vk {

// What a kernel may need to know about the device, queried once.
struct DeviceCaps {
    std::string name;
    std::uint32_t vendor_id = 0;
    std::uint32_t api_version = 0;
    VkPhysicalDeviceType type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    std::size_t memory_bytes = 0; // the largest device-local heap

    std::uint32_t max_workgroup_invocations = 128; // threads in one workgroup
    std::uint32_t max_workgroup_size[3] = {128, 128, 64};
    std::uint32_t max_group_count[3] = {65535, 65535, 65535};
    std::uint32_t max_shared_memory = 16384; // bytes of `shared` memory per workgroup
    std::uint32_t max_push_constants = 128;  // bytes
    std::uint32_t max_storage_buffer_range = 1u << 27;
    std::uint32_t subgroup_size = 32; // threads that run in lockstep (a warp, a SIMD-group)
    bool unified_memory = false;      // integrated GPU: tensors live in host-visible memory
    bool timestamps = false;          // the compute queue can write GPU timestamps
    double timestamp_period_ns = 1;   // nanoseconds per timestamp tick
    std::uint32_t timestamp_bits = 0; // valid low bits of a timestamp
};

// Process-wide Vulkan instance. Created by the backend at startup; null when the loader, a
// Vulkan 1.2 driver or a GPU is missing.
class Instance {
  public:
    struct PhysicalDevice {
        VkPhysicalDevice handle;
        std::uint32_t queue_family; // a family with compute, preferably without graphics
    };

    // Throws when Vulkan is missing or too old; the backend then reports no devices.
    Instance();
    ~Instance();
    Instance(const Instance&) = delete;
    Instance& operator=(const Instance&) = delete;

    VkInstance handle() const { return instance_.get(); }

    // Usable GPUs, best first (discrete, integrated, virtual; CPU implementations such as llvmpipe
    // only with MENSURFLOW_VULKAN_ALLOW_CPU=1).
    const std::vector<PhysicalDevice>& devices() const { return devices_; }

    bool portability() const { return portability_; }

  private:
    UniqueInstance instance_;
    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    bool portability_ = false;
    std::vector<PhysicalDevice> devices_;
};

// Validation messages of severity "error" seen so far. Validation is on when the environment has
// MENSURFLOW_VULKAN_VALIDATION=1 and the Khronos validation layer is installed; tests use the
// count to fail on misuse of the API.
std::size_t validation_errors();
bool validation_enabled();
// Whether synchronization validation (hazards between commands: missing barriers) is on as well.
bool sync_validation_enabled();

class Device {
  public:
    // index: the device's number in mensurflow (vulkan:<index>), for trace spans.
    Device(const Instance& instance, const Instance::PhysicalDevice& physical, int index = 0);

    // This device as mensurflow names it.
    mensurflow::Device id() const { return {DeviceType::Vulkan, index_}; }

    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    VkDevice handle() const { return device_.get(); }

    VkPhysicalDevice physical() const { return physical_; }

    VkQueue queue() const { return queue_; }

    std::uint32_t queue_family() const { return queue_family_; }

    std::mutex& queue_mutex() { return queue_mutex_; }

    const DeviceCaps& caps() const { return caps_; }

    MemoryPool& memory() { return *memory_; }

    PipelineRegistry& pipelines() { return *pipelines_; }

    Stream& stream() { return *stream_; }

    // A new tensor buffer; zero bytes gives a buffer without memory.
    std::shared_ptr<VulkanBuffer> allocate(std::size_t bytes);

    // After VK_ERROR_DEVICE_LOST nothing on the device works again; every later call throws.
    void mark_lost() { lost_.store(true); }

    void check_not_lost() const;

    // One reading of the GPU's timestamp clock (in ticks) and of std::chrono::steady_clock (in ns)
    // at the same moment, to place GPU timestamps on the host's timeline. False when the driver
    // has no calibrated timestamps (VK_KHR/EXT_calibrated_timestamps).
    bool gpu_clock_now(std::uint64_t& gpu_ticks, std::int64_t& host_ns) const;

  private:
    VkPhysicalDevice physical_;
    int index_;
    std::uint32_t queue_family_;
    DeviceCaps caps_;
    std::atomic<bool> lost_{false};
    PFN_vkGetCalibratedTimestampsEXT calibrate_ = nullptr; // null without the extension
    UniqueDevice device_;                                  // destroyed after everything below
    VkQueue queue_ = VK_NULL_HANDLE;
    std::mutex queue_mutex_;
    std::unique_ptr<MemoryPool> memory_;
    std::unique_ptr<PipelineRegistry> pipelines_;
    std::unique_ptr<Stream> stream_; // destroyed first, after waiting for the GPU
};

} // namespace mensurflow::vk
