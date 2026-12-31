// Detection through the Vulkan loader, opened at run time (context.cpp), so the library links without it.
#include "backends/vulkan/backend.hpp"
#include "backends/vulkan/context.hpp"

namespace mensurflow {

std::vector<std::string> vulkan_detect() {
    const VulkanInstance& instance = vulkan_instance();
    std::vector<std::string> names;
    for (VkPhysicalDevice gpu : instance.gpus) {
        VkPhysicalDeviceProperties properties = {};
        instance.vk.vkGetPhysicalDeviceProperties(gpu, &properties);
        names.push_back(properties.deviceName);
    }
    return names;
}

} // namespace mensurflow
