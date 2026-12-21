// Instance creation, GPU discovery, and logical device setup (see device.hpp).
#include "backends/vulkan/core/device.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace mensurflow::vk {

namespace {

std::atomic<std::size_t> validation_error_count{0};
std::atomic<bool> validation_on{false};
bool sync_validation_on = false; // set while the instance is created, read after

bool env_flag(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && std::strcmp(value, "0") != 0 && value[0] != '\0';
}

bool has_extension(const std::vector<VkExtensionProperties>& list, const char* name) {
    return std::any_of(list.begin(), list.end(), [&](const VkExtensionProperties& e) {
        return std::strcmp(e.extensionName, name) == 0;
    });
}

// The instance extensions of the implementation, or (layer != null) the ones a layer adds.
std::vector<VkExtensionProperties> instance_extensions(const char* layer = nullptr) {
    std::uint32_t count = 0;
    vkEnumerateInstanceExtensionProperties(layer, &count, nullptr);
    std::vector<VkExtensionProperties> list(count);
    vkEnumerateInstanceExtensionProperties(layer, &count, list.data());
    return list;
}

bool layer_has_extension(const char* layer, const char* name) {
    return has_extension(instance_extensions(layer), name);
}

std::vector<VkExtensionProperties> device_extensions(VkPhysicalDevice device) {
    std::uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> list(count);
    vkEnumerateDeviceExtensionProperties(device, nullptr, &count, list.data());
    return list;
}

bool has_layer(const char* name) {
    std::uint32_t count = 0;
    vkEnumerateInstanceLayerProperties(&count, nullptr);
    std::vector<VkLayerProperties> list(count);
    vkEnumerateInstanceLayerProperties(&count, list.data());
    return std::any_of(list.begin(), list.end(), [&](const VkLayerProperties& l) {
        return std::strcmp(l.layerName, name) == 0;
    });
}

VKAPI_ATTR VkBool32 VKAPI_CALL on_validation_message(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        ++validation_error_count;
        std::fprintf(stderr, "[vulkan validation] %s\n", data->pMessage);
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        std::fprintf(stderr, "[vulkan validation warning] %s\n", data->pMessage);
    }
    return VK_FALSE;
}

int type_rank(VkPhysicalDeviceType type) {
    switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
        return 0;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
        return 1;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
        return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
        return 4;
    default:
        return 3;
    }
}

// A queue family that can run compute shaders: one without graphics if the GPU has it (AMD and
// NVIDIA expose an async-compute family), otherwise any. -1 if none.
int compute_family(VkPhysicalDevice device) {
    std::uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());
    int any = -1;
    for (std::uint32_t i = 0; i < count; ++i) {
        const VkQueueFlags flags = families[i].queueFlags;
        if (!(flags & VK_QUEUE_COMPUTE_BIT) || families[i].queueCount == 0) {
            continue;
        }
        if (!(flags & VK_QUEUE_GRAPHICS_BIT)) {
            return static_cast<int>(i);
        }
        if (any < 0) {
            any = static_cast<int>(i);
        }
    }
    return any;
}

// The device is usable when it speaks Vulkan 1.2 and has timeline semaphores (the stream's clock).
bool supports_timeline(VkPhysicalDevice device) {
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(device, &properties);
    if (properties.apiVersion < VK_API_VERSION_1_2) {
        return false;
    }
    auto v12 = make<VkPhysicalDeviceVulkan12Features>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    auto features = make<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    features.pNext = &v12;
    vkGetPhysicalDeviceFeatures2(device, &features);
    return v12.timelineSemaphore == VK_TRUE;
}

DeviceCaps query_caps(VkPhysicalDevice device) {
    auto subgroup = make<VkPhysicalDeviceSubgroupProperties>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES);
    auto properties2 =
        make<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
    properties2.pNext = &subgroup;
    vkGetPhysicalDeviceProperties2(device, &properties2);
    const VkPhysicalDeviceProperties& p = properties2.properties;
    const VkPhysicalDeviceLimits& limits = p.limits;

    DeviceCaps caps;
    caps.name = p.deviceName;
    caps.vendor_id = p.vendorID;
    caps.api_version = p.apiVersion;
    caps.type = p.deviceType;
    caps.max_workgroup_invocations = limits.maxComputeWorkGroupInvocations;
    for (int i = 0; i < 3; ++i) {
        caps.max_workgroup_size[i] = limits.maxComputeWorkGroupSize[i];
        caps.max_group_count[i] = limits.maxComputeWorkGroupCount[i];
    }
    caps.max_shared_memory = limits.maxComputeSharedMemorySize;
    caps.max_push_constants = limits.maxPushConstantsSize;
    caps.max_storage_buffer_range = limits.maxStorageBufferRange;
    caps.subgroup_size = subgroup.subgroupSize == 0 ? 32 : subgroup.subgroupSize;
    caps.timestamps = limits.timestampComputeAndGraphics == VK_TRUE;
    caps.timestamp_period_ns = limits.timestampPeriod > 0 ? limits.timestampPeriod : 1.0;
    caps.unified_memory = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                          p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;

    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(device, &memory);
    for (std::uint32_t i = 0; i < memory.memoryHeapCount; ++i) {
        if (memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            caps.memory_bytes =
                std::max<std::size_t>(caps.memory_bytes, memory.memoryHeaps[i].size);
        }
    }
    return caps;
}

} // namespace

std::size_t validation_errors() { return validation_error_count.load(); }

bool validation_enabled() { return validation_on.load(); }

bool sync_validation_enabled() { return validation_on.load() && sync_validation_on; }

Instance::Instance() {
    if (!load_vulkan()) {
        throw std::runtime_error("Vulkan: no loader found");
    }
    std::uint32_t version = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion != nullptr) {
        vkEnumerateInstanceVersion(&version);
    }
    if (version < VK_API_VERSION_1_2) {
        throw std::runtime_error("Vulkan: the loader is older than 1.2");
    }

    const auto available = instance_extensions();
    std::vector<const char*> extensions;
    std::vector<const char*> layers;
    VkInstanceCreateFlags flags = 0;
    // MoltenVK (macOS) is a "portability" implementation: it is listed only when asked for.
    if (has_extension(available, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        portability_ = true;
    }
    bool validation = env_flag("MENSURFLOW_VULKAN_VALIDATION") &&
                      has_layer("VK_LAYER_KHRONOS_validation") &&
                      has_extension(available, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    if (validation) {
        layers.push_back("VK_LAYER_KHRONOS_validation");
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    auto app = make<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
    app.pApplicationName = "mensurflow";
    app.pEngineName = "mensurflow";
    app.apiVersion = VK_API_VERSION_1_2;
    auto info = make<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    info.flags = flags;
    info.pApplicationInfo = &app;
    info.enabledExtensionCount = static_cast<std::uint32_t>(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();
    info.enabledLayerCount = static_cast<std::uint32_t>(layers.size());
    info.ppEnabledLayerNames = layers.data();
    // With validation, also turn on synchronization validation: it reports missing or wrong
    // barriers (read-after-write and write-after-read hazards between commands).
    const VkValidationFeatureEnableEXT validation_features[] = {
        VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT};
    auto features = make<VkValidationFeaturesEXT>(VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT);
    features.enabledValidationFeatureCount = 1;
    features.pEnabledValidationFeatures = validation_features;
    if (validation && layer_has_extension("VK_LAYER_KHRONOS_validation",
                                          VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME)) {
        extensions.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
        info.enabledExtensionCount = static_cast<std::uint32_t>(extensions.size());
        info.ppEnabledExtensionNames = extensions.data(); // push_back may have moved the array
        info.pNext = &features;
        sync_validation_on = true;
    }
    VkInstance instance = VK_NULL_HANDLE;
    VkResult result = vkCreateInstance(&info, nullptr, &instance);
    if (validation && result == VK_ERROR_LAYER_NOT_PRESENT) {
        // The layer is listed but its library does not load (on macOS: Homebrew's manifest names
        // the dylib without a path; set DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib). Validation
        // is a debugging aid, so go on without it rather than losing the backend.
        std::fprintf(stderr, "mensurflow: the Vulkan validation layer did not load; running "
                             "without validation\n");
        validation = false;
        extensions.pop_back(); // debug utils
        if (sync_validation_on) {
            extensions.pop_back(); // validation features
            sync_validation_on = false;
            info.pNext = nullptr;
        }
        info.enabledExtensionCount = static_cast<std::uint32_t>(extensions.size());
        info.enabledLayerCount = 0;
        result = vkCreateInstance(&info, nullptr, &instance);
    }
    check(result, "vkCreateInstance");
    instance_.reset(instance);
    load_instance_functions(instance);

    if (validation) {
        auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
        if (create != nullptr) {
            auto messenger = make<VkDebugUtilsMessengerCreateInfoEXT>(
                VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT);
            messenger.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            messenger.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                    VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                    VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            messenger.pfnUserCallback = on_validation_message;
            check(create(instance, &messenger, nullptr, &messenger_),
                  "vkCreateDebugUtilsMessengerEXT");
            validation_on = true;
        }
    }

    std::uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> physical(count);
    vkEnumeratePhysicalDevices(instance, &count, physical.data());
    const bool allow_cpu = env_flag("MENSURFLOW_VULKAN_ALLOW_CPU");
    for (VkPhysicalDevice device : physical) {
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(device, &properties);
        if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && !allow_cpu) {
            continue;
        }
        const int family = compute_family(device);
        if (family < 0 || !supports_timeline(device)) {
            continue;
        }
        devices_.push_back({device, static_cast<std::uint32_t>(family)});
    }
    std::stable_sort(devices_.begin(), devices_.end(), [](const auto& a, const auto& b) {
        VkPhysicalDeviceProperties pa, pb;
        vkGetPhysicalDeviceProperties(a.handle, &pa);
        vkGetPhysicalDeviceProperties(b.handle, &pb);
        return type_rank(pa.deviceType) < type_rank(pb.deviceType);
    });
}

Instance::~Instance() {
    if (messenger_ != VK_NULL_HANDLE) {
        auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_.get(), "vkDestroyDebugUtilsMessengerEXT"));
        if (destroy != nullptr) {
            destroy(instance_.get(), messenger_, nullptr);
        }
    }
}

Device::Device(const Instance& instance, const Instance::PhysicalDevice& physical, int index)
    : physical_(physical.handle), index_(index), queue_family_(physical.queue_family),
      caps_(query_caps(physical.handle)) {
    const auto available = device_extensions(physical_);
    std::vector<const char*> extensions;
    // Required by the spec whenever a portability implementation (MoltenVK) lists it.
    if (instance.portability() && has_extension(available, "VK_KHR_portability_subset")) {
        extensions.push_back("VK_KHR_portability_subset");
    }
    // Lets trace spans of GPU timestamps line up with the host's spans (stream.cpp).
    const char* calibrate_name = nullptr;
    if (has_extension(available, "VK_KHR_calibrated_timestamps")) {
        extensions.push_back("VK_KHR_calibrated_timestamps");
        calibrate_name = "vkGetCalibratedTimestampsKHR";
    } else if (has_extension(available, "VK_EXT_calibrated_timestamps")) {
        extensions.push_back("VK_EXT_calibrated_timestamps");
        calibrate_name = "vkGetCalibratedTimestampsEXT";
    }

    // Timestamps also need the queue family to count them.
    std::uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &family_count, families.data());
    caps_.timestamp_bits =
        queue_family_ < family_count ? families[queue_family_].timestampValidBits : 0;
    caps_.timestamps = caps_.timestamps && caps_.timestamp_bits > 0;

    const float priority = 1.0f;
    auto queue = make<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    queue.queueFamilyIndex = queue_family_;
    queue.queueCount = 1;
    queue.pQueuePriorities = &priority;

    auto v12 = make<VkPhysicalDeviceVulkan12Features>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    v12.timelineSemaphore = VK_TRUE;
    auto features = make<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    features.pNext = &v12;

    auto info = make<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    info.pNext = &features;
    info.queueCreateInfoCount = 1;
    info.pQueueCreateInfos = &queue;
    info.enabledExtensionCount = static_cast<std::uint32_t>(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();
    VkDevice device = VK_NULL_HANDLE;
    check(vkCreateDevice(physical_, &info, nullptr, &device), "vkCreateDevice");
    device_.reset(device);
    vkGetDeviceQueue(device, queue_family_, 0, &queue_);
    if (calibrate_name != nullptr) {
        calibrate_ = reinterpret_cast<PFN_vkGetCalibratedTimestampsEXT>(
            vkGetInstanceProcAddr(instance.handle(), calibrate_name));
    }

    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(physical_, &memory);
    memory_ = std::make_unique<MemoryPool>(device, memory, caps_.unified_memory);
    pipelines_ = std::make_unique<PipelineRegistry>(device, id());
    stream_ = std::make_unique<Stream>(*this);
}

Device::~Device() {
    // Drain the GPU, then destroy. The stream is the only one that submits to the queue, and
    // synchronize() waits on its timeline for the last batch it submitted: after it, nothing runs
    // on the device. Only when that fails (a lost device) is the queue waited on directly.
    // (vkDeviceWaitIdle or vkQueueWaitIdle here would be redundant, and on MoltenVK the validation
    // layer's synchronization checks, layers 1.4.363, crash inside both.)
    bool drained = false;
    if (stream_) {
        try {
            stream_->synchronize(); // submits whatever is still only recorded, then waits
            drained = true;
        } catch (...) {
        }
    }
    if (!drained && queue_ != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        vkQueueWaitIdle(queue_);
    }
    stream_.reset();
    pipelines_.reset();
    memory_.reset(); // the GPU is idle, so every cached allocation is freed
}

std::shared_ptr<VulkanBuffer> Device::allocate(std::size_t bytes) {
    check_not_lost();
    return std::make_shared<VulkanBuffer>(*this, bytes);
}

bool Device::gpu_clock_now(std::uint64_t& gpu_ticks, std::int64_t& host_ns) const {
    if (calibrate_ == nullptr) {
        return false;
    }
    // Bracket the device reading with two host readings and take their middle: this avoids
    // relying on which host clock the driver's own host domain means.
    auto info = make<VkCalibratedTimestampInfoEXT>(VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT);
    info.timeDomain = VK_TIME_DOMAIN_DEVICE_EXT;
    std::uint64_t deviation = 0;
    const auto before = std::chrono::steady_clock::now();
    const VkResult result = calibrate_(device_.get(), 1, &info, &gpu_ticks, &deviation);
    const auto after = std::chrono::steady_clock::now();
    if (result != VK_SUCCESS) {
        return false;
    }
    const auto ns = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
    };
    host_ns = ns(before) + (ns(after) - ns(before)) / 2;
    return true;
}

void Device::check_not_lost() const {
    if (lost_.load()) {
        throw std::runtime_error("Vulkan: device " + caps_.name +
                                 " was lost (VK_ERROR_DEVICE_LOST); restart the program");
    }
}

} // namespace mensurflow::vk
