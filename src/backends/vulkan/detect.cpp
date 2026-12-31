// Detection through the Vulkan loader, opened at run time, so the library links without it. Only the
// Vulkan headers are needed to build this file.
#include "backend.hpp"

#include "device/device.hpp"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <cstring>

namespace mensurflow {

std::vector<std::string> vulkan_detect() {
    // Homebrew's loader is not on macOS's default library search path.
    void* library = open_library({"libvulkan.so.1", "vulkan-1.dll", "libvulkan.1.dylib",
                                  "/opt/homebrew/lib/libvulkan.1.dylib", "/usr/local/lib/libvulkan.1.dylib"});
    if (!library) {
        return {};
    }
    auto get_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(find_symbol(library, "vkGetInstanceProcAddr"));
    if (!get_proc) {
        return {};
    }
    auto enumerate_extensions = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
        get_proc(nullptr, "vkEnumerateInstanceExtensionProperties"));
    auto create_instance = reinterpret_cast<PFN_vkCreateInstance>(get_proc(nullptr, "vkCreateInstance"));
    if (!enumerate_extensions || !create_instance) {
        return {};
    }

    // MoltenVK (macOS) only shows up when the instance asks for portability devices.
    uint32_t extension_count = 0;
    enumerate_extensions(nullptr, &extension_count, nullptr);
    std::vector<VkExtensionProperties> extensions(extension_count);
    enumerate_extensions(nullptr, &extension_count, extensions.data());
    bool portability = false;
    for (const VkExtensionProperties& e : extensions) {
        portability |= std::strcmp(e.extensionName, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0;
    }
    const char* portability_name = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;

    VkApplicationInfo app = {};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "mensurflow";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &app;
    if (portability) {
        info.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        info.enabledExtensionCount = 1;
        info.ppEnabledExtensionNames = &portability_name;
    }
    VkInstance instance = VK_NULL_HANDLE;
    if (create_instance(&info, nullptr, &instance) != VK_SUCCESS) {
        return {};
    }

    auto enumerate_devices = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
        get_proc(instance, "vkEnumeratePhysicalDevices"));
    auto get_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        get_proc(instance, "vkGetPhysicalDeviceProperties"));
    auto destroy_instance = reinterpret_cast<PFN_vkDestroyInstance>(get_proc(instance, "vkDestroyInstance"));

    std::vector<std::string> names;
    uint32_t device_count = 0;
    if (enumerate_devices && get_properties && enumerate_devices(instance, &device_count, nullptr) == VK_SUCCESS) {
        std::vector<VkPhysicalDevice> devices(device_count);
        enumerate_devices(instance, &device_count, devices.data());
        for (VkPhysicalDevice device : devices) {
            VkPhysicalDeviceProperties properties = {};
            get_properties(device, &properties);
            if (properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) {
                names.push_back(properties.deviceName);
            }
        }
    }
    if (destroy_instance) {
        destroy_instance(instance, nullptr);
    }
    return names;
}

} // namespace mensurflow
