// RAII for Vulkan objects. Every handle has exactly one owner, can be moved but not copied, and is
// destroyed by its owner's destructor, so no code path can leak one or destroy it twice.
//
// Objects that hold several handles declare them in creation order: C++ destroys members in
// reverse declaration order, which is exactly the order Vulkan requires (a pipeline before its
// layout, everything before the VkDevice).
#pragma once

#include "backends/vulkan/core/vulkan.hpp"

#include <utility>

namespace mensurflow::vk {

// Owns one handle created from a VkDevice. The destroy function is looked up when the handle is
// destroyed, not when this template is instantiated, because the entry points are loaded at run
// time (vulkan.hpp): Destroy is a pointer to the variable holding the function pointer.
template <typename T, typename DestroyFn, DestroyFn* Destroy> class Owned {
  public:
    Owned() = default;

    Owned(VkDevice device, T handle) : device_(device), handle_(handle) {}

    ~Owned() { reset(); }

    Owned(const Owned&) = delete;
    Owned& operator=(const Owned&) = delete;

    Owned(Owned&& other) noexcept
        : device_(other.device_), handle_(std::exchange(other.handle_, T(VK_NULL_HANDLE))) {}

    Owned& operator=(Owned&& other) noexcept {
        if (this != &other) {
            reset();
            device_ = other.device_;
            handle_ = std::exchange(other.handle_, T(VK_NULL_HANDLE));
        }
        return *this;
    }

    void reset() {
        if (handle_ != T(VK_NULL_HANDLE)) {
            (*Destroy)(device_, handle_, nullptr);
            handle_ = T(VK_NULL_HANDLE);
        }
    }

    T get() const { return handle_; }

    explicit operator bool() const { return handle_ != T(VK_NULL_HANDLE); }

  private:
    VkDevice device_ = VK_NULL_HANDLE;
    T handle_ = T(VK_NULL_HANDLE);
};

using ShaderModule = Owned<VkShaderModule, PFN_vkDestroyShaderModule, &vkDestroyShaderModule>;
using Pipeline = Owned<VkPipeline, PFN_vkDestroyPipeline, &vkDestroyPipeline>;
using PipelineLayout =
    Owned<VkPipelineLayout, PFN_vkDestroyPipelineLayout, &vkDestroyPipelineLayout>;
using DescriptorSetLayout =
    Owned<VkDescriptorSetLayout, PFN_vkDestroyDescriptorSetLayout, &vkDestroyDescriptorSetLayout>;
using DescriptorPool =
    Owned<VkDescriptorPool, PFN_vkDestroyDescriptorPool, &vkDestroyDescriptorPool>;
using PipelineCache = Owned<VkPipelineCache, PFN_vkDestroyPipelineCache, &vkDestroyPipelineCache>;
using CommandPool = Owned<VkCommandPool, PFN_vkDestroyCommandPool, &vkDestroyCommandPool>;
using Semaphore = Owned<VkSemaphore, PFN_vkDestroySemaphore, &vkDestroySemaphore>;
using QueryPool = Owned<VkQueryPool, PFN_vkDestroyQueryPool, &vkDestroyQueryPool>;
using BufferHandle = Owned<VkBuffer, PFN_vkDestroyBuffer, &vkDestroyBuffer>;
using DeviceMemory = Owned<VkDeviceMemory, PFN_vkFreeMemory, &vkFreeMemory>;

// VkInstance and VkDevice are destroyed without a parent device, so they get their own owners.
class UniqueInstance {
  public:
    UniqueInstance() = default;

    explicit UniqueInstance(VkInstance instance) : instance_(instance) {}

    ~UniqueInstance() {
        if (instance_ != VK_NULL_HANDLE) {
            vkDestroyInstance(instance_, nullptr);
        }
    }

    UniqueInstance(const UniqueInstance&) = delete;
    UniqueInstance& operator=(const UniqueInstance&) = delete;

    // Takes ownership of a newly created instance; only called while empty.
    void reset(VkInstance instance) { instance_ = instance; }

    VkInstance get() const { return instance_; }

  private:
    VkInstance instance_ = VK_NULL_HANDLE;
};

class UniqueDevice {
  public:
    UniqueDevice() = default;

    explicit UniqueDevice(VkDevice device) : device_(device) {}

    ~UniqueDevice() {
        if (device_ != VK_NULL_HANDLE) {
            vkDestroyDevice(device_, nullptr);
        }
    }

    UniqueDevice(const UniqueDevice&) = delete;
    UniqueDevice& operator=(const UniqueDevice&) = delete;

    // Takes ownership of a newly created device; only called while empty.
    void reset(VkDevice device) { device_ = device; }

    VkDevice get() const { return device_; }

  private:
    VkDevice device_ = VK_NULL_HANDLE;
};

} // namespace mensurflow::vk
