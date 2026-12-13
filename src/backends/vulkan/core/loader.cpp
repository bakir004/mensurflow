// Run-time loading of the Vulkan loader (see vulkan.hpp).
#include "backends/vulkan/core/vulkan.hpp"

#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace mensurflow::vk {

namespace {

void* open_library(const std::string& path) {
#ifdef _WIN32
    // A candidate that is not a loadable DLL (a wrong MENSURFLOW_VULKAN_LOADER) must fail quietly
    // and let the next one be tried, not stop the process on a modal "Bad Image" popup.
    DWORD previous_mode = 0;
    SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX, &previous_mode);
    void* library = reinterpret_cast<void*>(LoadLibraryA(path.c_str()));
    SetThreadErrorMode(previous_mode, nullptr);
    return library;
#else
    return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

void* find_symbol(void* library, const char* name) {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name));
#else
    return dlsym(library, name);
#endif
}

std::vector<std::string> candidates() {
    std::vector<std::string> out;
    if (const char* env = std::getenv("MENSURFLOW_VULKAN_LOADER")) {
        out.emplace_back(env);
    }
#ifdef MENSURFLOW_VULKAN_LOADER_PATH
    out.emplace_back(MENSURFLOW_VULKAN_LOADER_PATH); // the loader CMake linked the check against
#endif
#if defined(_WIN32)
    out.emplace_back("vulkan-1.dll");
#elif defined(__APPLE__)
    // dlopen does not search Homebrew's prefix, so its paths are listed explicitly. MoltenVK alone
    // also works: it exports vkGetInstanceProcAddr itself.
    out.emplace_back("libvulkan.1.dylib");
    out.emplace_back("/opt/homebrew/lib/libvulkan.1.dylib");
    out.emplace_back("/usr/local/lib/libvulkan.1.dylib");
    if (const char* sdk = std::getenv("VULKAN_SDK")) {
        out.emplace_back(std::string(sdk) + "/lib/libvulkan.1.dylib");
    }
    out.emplace_back("libMoltenVK.dylib");
    out.emplace_back("/opt/homebrew/lib/libMoltenVK.dylib");
#else
    out.emplace_back("libvulkan.so.1");
    out.emplace_back("libvulkan.so");
#endif
    return out;
}

bool load_once() {
    void* library = nullptr;
    for (const std::string& path : candidates()) {
        if ((library = open_library(path)) != nullptr) {
            break;
        }
    }
    if (library == nullptr) {
        return false;
    }
    // The library stays loaded for the life of the process: Tensors may be freed during static
    // destruction, after which their buffers still call into it.
    vkGetInstanceProcAddr =
        reinterpret_cast<PFN_vkGetInstanceProcAddr>(find_symbol(library, "vkGetInstanceProcAddr"));
    if (vkGetInstanceProcAddr == nullptr) {
        return false;
    }
#define MENSURFLOW_VK_LOAD_GLOBAL(name)                                                            \
    name = reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(VK_NULL_HANDLE, #name));
    MENSURFLOW_VK_GLOBAL_FUNCTIONS(MENSURFLOW_VK_LOAD_GLOBAL)
#undef MENSURFLOW_VK_LOAD_GLOBAL
    // vkEnumerateInstanceVersion is missing from 1.0 loaders; everything else is required.
    return vkCreateInstance != nullptr && vkEnumerateInstanceExtensionProperties != nullptr &&
           vkEnumerateInstanceLayerProperties != nullptr;
}

} // namespace

bool load_vulkan() {
    static std::once_flag once;
    static bool loaded = false;
    std::call_once(once, [] { loaded = load_once(); });
    return loaded;
}

void load_instance_functions(VkInstance instance) {
#define MENSURFLOW_VK_LOAD_INSTANCE(name)                                                          \
    name = reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(instance, #name));                   \
    if (name == nullptr) {                                                                         \
        throw std::runtime_error("Vulkan: the driver does not provide " #name);                    \
    }
    MENSURFLOW_VK_INSTANCE_FUNCTIONS(MENSURFLOW_VK_LOAD_INSTANCE)
#undef MENSURFLOW_VK_LOAD_INSTANCE
}

const char* result_name(VkResult result) {
    switch (result) {
#define MENSURFLOW_VK_RESULT(name)                                                                 \
    case name:                                                                                     \
        return #name;
        MENSURFLOW_VK_RESULT(VK_SUCCESS)
        MENSURFLOW_VK_RESULT(VK_NOT_READY)
        MENSURFLOW_VK_RESULT(VK_TIMEOUT)
        MENSURFLOW_VK_RESULT(VK_INCOMPLETE)
        MENSURFLOW_VK_RESULT(VK_ERROR_OUT_OF_HOST_MEMORY)
        MENSURFLOW_VK_RESULT(VK_ERROR_OUT_OF_DEVICE_MEMORY)
        MENSURFLOW_VK_RESULT(VK_ERROR_INITIALIZATION_FAILED)
        MENSURFLOW_VK_RESULT(VK_ERROR_DEVICE_LOST)
        MENSURFLOW_VK_RESULT(VK_ERROR_MEMORY_MAP_FAILED)
        MENSURFLOW_VK_RESULT(VK_ERROR_LAYER_NOT_PRESENT)
        MENSURFLOW_VK_RESULT(VK_ERROR_EXTENSION_NOT_PRESENT)
        MENSURFLOW_VK_RESULT(VK_ERROR_FEATURE_NOT_PRESENT)
        MENSURFLOW_VK_RESULT(VK_ERROR_INCOMPATIBLE_DRIVER)
        MENSURFLOW_VK_RESULT(VK_ERROR_TOO_MANY_OBJECTS)
        MENSURFLOW_VK_RESULT(VK_ERROR_FORMAT_NOT_SUPPORTED)
        MENSURFLOW_VK_RESULT(VK_ERROR_FRAGMENTED_POOL)
        MENSURFLOW_VK_RESULT(VK_ERROR_OUT_OF_POOL_MEMORY)
        MENSURFLOW_VK_RESULT(VK_ERROR_UNKNOWN)
#undef MENSURFLOW_VK_RESULT
    default:
        return "an unknown VkResult";
    }
}

} // namespace mensurflow::vk
