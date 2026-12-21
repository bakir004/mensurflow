// The Vulkan API as the backend sees it: the headers without prototypes, the entry points loaded
// at run time, and the error type every failed call turns into.
//
// The library never links libvulkan. load_vulkan() opens the loader (or MoltenVK) with dlopen and
// fills one function pointer per entry point below, named exactly like the Vulkan function, so the
// rest of the backend calls vkCreateBuffer(...) as usual. On a machine without a Vulkan driver
// load_vulkan() returns false and the backend reports no devices instead of the program failing to
// start. This is what volk does; we list only the ~60 functions the backend uses.
#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <stdexcept>
#include <string>

namespace mensurflow::vk {

// Loaded before an instance exists.
#define MENSURFLOW_VK_GLOBAL_FUNCTIONS(X)                                                          \
    X(vkCreateInstance)                                                                            \
    X(vkEnumerateInstanceExtensionProperties)                                                      \
    X(vkEnumerateInstanceLayerProperties)                                                          \
    X(vkEnumerateInstanceVersion)

// Loaded through vkGetInstanceProcAddr once the instance exists. Device functions are loaded the
// same way: they then go through the loader's trampoline, which costs one indirect call and lets
// a single table serve every device.
#define MENSURFLOW_VK_INSTANCE_FUNCTIONS(X)                                                        \
    X(vkDestroyInstance)                                                                           \
    X(vkEnumeratePhysicalDevices)                                                                  \
    X(vkGetPhysicalDeviceProperties)                                                               \
    X(vkGetPhysicalDeviceProperties2)                                                              \
    X(vkGetPhysicalDeviceFeatures2)                                                                \
    X(vkGetPhysicalDeviceQueueFamilyProperties)                                                    \
    X(vkGetPhysicalDeviceMemoryProperties)                                                         \
    X(vkEnumerateDeviceExtensionProperties)                                                        \
    X(vkCreateDevice)                                                                              \
    X(vkDestroyDevice)                                                                             \
    X(vkGetDeviceQueue)                                                                            \
    X(vkDeviceWaitIdle)                                                                            \
    X(vkQueueWaitIdle)                                                                             \
    X(vkCreateBuffer)                                                                              \
    X(vkDestroyBuffer)                                                                             \
    X(vkGetBufferMemoryRequirements)                                                               \
    X(vkAllocateMemory)                                                                            \
    X(vkFreeMemory)                                                                                \
    X(vkBindBufferMemory)                                                                          \
    X(vkMapMemory)                                                                                 \
    X(vkUnmapMemory)                                                                               \
    X(vkCreateShaderModule)                                                                        \
    X(vkDestroyShaderModule)                                                                       \
    X(vkCreateDescriptorSetLayout)                                                                 \
    X(vkDestroyDescriptorSetLayout)                                                                \
    X(vkCreatePipelineLayout)                                                                      \
    X(vkDestroyPipelineLayout)                                                                     \
    X(vkCreatePipelineCache)                                                                       \
    X(vkDestroyPipelineCache)                                                                      \
    X(vkCreateComputePipelines)                                                                    \
    X(vkDestroyPipeline)                                                                           \
    X(vkCreateDescriptorPool)                                                                      \
    X(vkDestroyDescriptorPool)                                                                     \
    X(vkResetDescriptorPool)                                                                       \
    X(vkAllocateDescriptorSets)                                                                    \
    X(vkUpdateDescriptorSets)                                                                      \
    X(vkCreateCommandPool)                                                                         \
    X(vkDestroyCommandPool)                                                                        \
    X(vkAllocateCommandBuffers)                                                                    \
    X(vkResetCommandBuffer)                                                                        \
    X(vkBeginCommandBuffer)                                                                        \
    X(vkEndCommandBuffer)                                                                          \
    X(vkCmdBindPipeline)                                                                           \
    X(vkCmdBindDescriptorSets)                                                                     \
    X(vkCmdPushConstants)                                                                          \
    X(vkCmdDispatch)                                                                               \
    X(vkCmdPipelineBarrier)                                                                        \
    X(vkCmdCopyBuffer)                                                                             \
    X(vkCmdFillBuffer)                                                                             \
    X(vkCreateQueryPool)                                                                           \
    X(vkDestroyQueryPool)                                                                          \
    X(vkCmdResetQueryPool)                                                                         \
    X(vkCmdWriteTimestamp)                                                                         \
    X(vkGetQueryPoolResults)                                                                       \
    X(vkQueueSubmit)                                                                               \
    X(vkCreateSemaphore)                                                                           \
    X(vkDestroySemaphore)                                                                          \
    X(vkWaitSemaphores)                                                                            \
    X(vkGetSemaphoreCounterValue)

// One pointer per entry point, null until load_vulkan() / load_instance_functions() run.
#define MENSURFLOW_VK_DECLARE(name) inline PFN_##name name = nullptr;
MENSURFLOW_VK_GLOBAL_FUNCTIONS(MENSURFLOW_VK_DECLARE)
MENSURFLOW_VK_INSTANCE_FUNCTIONS(MENSURFLOW_VK_DECLARE)
inline PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
#undef MENSURFLOW_VK_DECLARE

// Opens the Vulkan loader once per process and loads the global functions. False when no loader
// is installed. Search order: $MENSURFLOW_VULKAN_LOADER, the loader CMake found at build time,
// the platform's usual names (libvulkan.so.1, vulkan-1.dll, libvulkan.1.dylib, Homebrew's and the
// SDK's paths, MoltenVK).
bool load_vulkan();

// Loads every function of MENSURFLOW_VK_INSTANCE_FUNCTIONS for `instance`. Throws if one is
// missing (a driver older than Vulkan 1.2).
void load_instance_functions(VkInstance instance);

// "VK_ERROR_OUT_OF_DEVICE_MEMORY" etc.
const char* result_name(VkResult result);

// Every Vulkan call that can fail goes through check(); its message names the call and the code.
class VulkanError : public std::runtime_error {
  public:
    VulkanError(VkResult result, const std::string& what)
        : std::runtime_error("Vulkan: " + what + " failed with " + result_name(result)),
          result_(result) {}

    VkResult result() const { return result_; }

  private:
    VkResult result_;
};

// A Vulkan info struct with every field zero and its sType set: `auto info = make<VkBufferCreateInfo>(
// VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);`.
template <typename T> T make(VkStructureType type) {
    T value{};
    value.sType = type;
    return value;
}

inline void check(VkResult result, const char* what) {
    if (result != VK_SUCCESS) {
        throw VulkanError(result, what);
    }
}

} // namespace mensurflow::vk
