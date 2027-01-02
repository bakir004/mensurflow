// The Vulkan loader, devices, buffers, pipelines and runs. See context.hpp.
#include "backends/vulkan/context.hpp"

#include "backends/vulkan/backend.hpp"
#include "device/device.hpp"
#include "runtime/memory.hpp"
#include "tensor/tensor.hpp"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace mensurflow {

static bool has_extension(const std::vector<VkExtensionProperties>& list, const char* name) {
    for (const VkExtensionProperties& e : list) {
        if (std::strcmp(e.extensionName, name) == 0) {
            return true;
        }
    }
    return false;
}

static VulkanInstance create_instance() {
    VulkanInstance result;
    // MoltenVK (macOS) translates our SPIR-V to MSL with fast math by default, which assumes no NaN: x != x
    // folds to false, and sort, unique and the comparisons lose NaN. Off, unless the user chose otherwise.
#ifdef __APPLE__
    setenv("MVK_CONFIG_FAST_MATH_ENABLED", "0", 0);
#endif
    // Homebrew's loader is not on macOS's default library search path.
    void* library = open_library({"libvulkan.so.1", "vulkan-1.dll", "libvulkan.1.dylib",
                                  "/opt/homebrew/lib/libvulkan.1.dylib", "/usr/local/lib/libvulkan.1.dylib"});
    auto get_proc = library ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(find_symbol(library, "vkGetInstanceProcAddr"))
                            : nullptr;
    if (!get_proc) {
        return result;
    }
    auto enumerate_extensions = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
        get_proc(nullptr, "vkEnumerateInstanceExtensionProperties"));
    auto create = reinterpret_cast<PFN_vkCreateInstance>(get_proc(nullptr, "vkCreateInstance"));
    if (!enumerate_extensions || !create) {
        return result;
    }

    // MoltenVK (macOS) only shows up when the instance asks for portability devices.
    uint32_t count = 0;
    enumerate_extensions(nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> extensions(count);
    enumerate_extensions(nullptr, &count, extensions.data());
    const char* portability = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;

    VkApplicationInfo app = {};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "mensurflow";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &app;
    if (has_extension(extensions, portability)) {
        info.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        info.enabledExtensionCount = 1;
        info.ppEnabledExtensionNames = &portability;
    }
    if (create(&info, nullptr, &result.instance) != VK_SUCCESS) {
        result.instance = VK_NULL_HANDLE;
        return result;
    }

#define MF_VULKAN_LOAD(name) result.vk.name = reinterpret_cast<PFN_##name>(get_proc(result.instance, #name));
    MF_VULKAN_FUNCTIONS(MF_VULKAN_LOAD)
#undef MF_VULKAN_LOAD

    uint32_t gpu_count = 0;
    if (result.vk.vkEnumeratePhysicalDevices(result.instance, &gpu_count, nullptr) != VK_SUCCESS) {
        return result;
    }
    std::vector<VkPhysicalDevice> gpus(gpu_count);
    result.vk.vkEnumeratePhysicalDevices(result.instance, &gpu_count, gpus.data());
    for (VkPhysicalDevice gpu : gpus) {
        VkPhysicalDeviceProperties properties = {};
        result.vk.vkGetPhysicalDeviceProperties(gpu, &properties);
        // llvmpipe and SwiftShader run on the CPU, which the cpu device already uses, faster.
        if (properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) {
            result.gpus.push_back(gpu);
        }
    }
    return result;
}

const VulkanInstance& vulkan_instance() {
    static const VulkanInstance instance = create_instance(); // never destroyed: drivers stay loaded
    return instance;
}

void vulkan_check(VkResult result, const VulkanContext& ctx, const char* what) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error("mensurflow: " + ctx.name + ": " + what + " failed (VkResult " +
                                 std::to_string(int(result)) + ")");
    }
}

// The kernels fold across threads with subgroup shuffles (kernels/prelude.h): Vulkan 1.1 has them on every
// desktop driver and on MoltenVK, but a device may leave them out.
static void require_subgroups(const VulkanContext& ctx) {
    if (!ctx.vk->vkGetPhysicalDeviceProperties2) {
        return; // a 1.0 loader: the shaders' own check (pipeline creation) reports it
    }
    VkPhysicalDeviceSubgroupProperties subgroups = {};
    subgroups.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 properties = {};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &subgroups;
    ctx.vk->vkGetPhysicalDeviceProperties2(ctx.gpu, &properties);
    const VkSubgroupFeatureFlags needed =
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
    if ((subgroups.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0 || (subgroups.supportedOperations & needed) != needed) {
        throw std::runtime_error("mensurflow: " + ctx.name + " (" + ctx.properties.deviceName +
                                 ") has no subgroup shuffles in compute shaders, which the Vulkan kernels need");
    }
}

static void open_device(VulkanContext& ctx, int index) {
    const VulkanInstance& instance = vulkan_instance();
    const VulkanFunctions& vk = instance.vk;
    ctx.vk = &vk;
    ctx.gpu = instance.gpus.at(size_t(index));
    ctx.index = index;
    ctx.name = "vulkan:" + std::to_string(index);
    vk.vkGetPhysicalDeviceProperties(ctx.gpu, &ctx.properties);
    vk.vkGetPhysicalDeviceMemoryProperties(ctx.gpu, &ctx.memory);
    require_subgroups(ctx);

    // The first queue family with compute.
    uint32_t family_count = 0;
    vk.vkGetPhysicalDeviceQueueFamilyProperties(ctx.gpu, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vk.vkGetPhysicalDeviceQueueFamilyProperties(ctx.gpu, &family_count, families.data());
    uint32_t family = family_count;
    for (uint32_t i = 0; i < family_count && family == family_count; ++i) {
        if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            family = i;
        }
    }
    if (family == family_count) {
        throw std::runtime_error("mensurflow: " + ctx.name + " has no compute queue");
    }

    // A portability device (MoltenVK) must enable VK_KHR_portability_subset.
    uint32_t extension_count = 0;
    vk.vkEnumerateDeviceExtensionProperties(ctx.gpu, nullptr, &extension_count, nullptr);
    std::vector<VkExtensionProperties> extensions(extension_count);
    vk.vkEnumerateDeviceExtensionProperties(ctx.gpu, nullptr, &extension_count, extensions.data());
    const char* portability_subset = "VK_KHR_portability_subset";

    // The kernels of i64 and bool tensors need 64-bit integers and byte buffers (cmake/vulkan_kernels.cmake):
    // turned on where the GPU has them; f32 kernels need neither.
    const char* byte_buffers = "VK_KHR_8bit_storage";
    const bool has_bytes = has_extension(extensions, byte_buffers);
    VkPhysicalDevice8BitStorageFeaturesKHR bytes = {};
    bytes.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 features = {};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = has_bytes ? &bytes : nullptr;
    if (vk.vkGetPhysicalDeviceFeatures2) {
        vk.vkGetPhysicalDeviceFeatures2(ctx.gpu, &features);
    }
    ctx.int64 = features.features.shaderInt64 == VK_TRUE;
    ctx.bytes = has_bytes && bytes.storageBuffer8BitAccess == VK_TRUE;
    VkPhysicalDevice8BitStorageFeaturesKHR enable_bytes = {};
    enable_bytes.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES_KHR;
    enable_bytes.storageBuffer8BitAccess = ctx.bytes ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceFeatures2 enable = {};
    enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    enable.pNext = ctx.bytes ? &enable_bytes : nullptr;
    enable.features.shaderInt64 = ctx.int64 ? VK_TRUE : VK_FALSE;
    std::vector<const char*> names;
    if (has_extension(extensions, portability_subset)) {
        names.push_back(portability_subset);
    }
    if (ctx.bytes) {
        names.push_back(byte_buffers);
    }

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue = {};
    queue.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue.queueFamilyIndex = family;
    queue.queueCount = 1;
    queue.pQueuePriorities = &priority;
    VkDeviceCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    info.pNext = vk.vkGetPhysicalDeviceFeatures2 ? &enable : nullptr;
    info.queueCreateInfoCount = 1;
    info.pQueueCreateInfos = &queue;
    info.enabledExtensionCount = uint32_t(names.size());
    info.ppEnabledExtensionNames = names.data();
    vulkan_check(vk.vkCreateDevice(ctx.gpu, &info, nullptr, &ctx.device), ctx, "vkCreateDevice");
    vk.vkGetDeviceQueue(ctx.device, family, 0, &ctx.queue);
    ctx.timestamp_bits = families[family].timestampValidBits;

    VkCommandPoolCreateInfo pool = {};
    pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool.queueFamilyIndex = family;
    vulkan_check(vk.vkCreateCommandPool(ctx.device, &pool, nullptr, &ctx.pool), ctx, "vkCreateCommandPool");
}

VulkanContext& vulkan_context(int index) {
    // Never destroyed (allocated once, never freed), like the instance: storages freed while the
    // program exits still release their buffers through their context.
    static std::mutex& creating = *new std::mutex;
    static std::map<int, std::unique_ptr<VulkanContext>>& contexts = *new std::map<int, std::unique_ptr<VulkanContext>>;
    std::lock_guard<std::mutex> guard(creating);
    std::unique_ptr<VulkanContext>& ctx = contexts[index];
    if (!ctx) {
        auto opened = std::make_unique<VulkanContext>();
        open_device(*opened, index);
        ctx = std::move(opened);
    }
    return *ctx;
}

// The first memory type allowed by `type_bits` with every `required` flag, preferring one that also has
// every `preferred` flag. UINT32_MAX if there is none.
static uint32_t memory_type(const VulkanContext& ctx, uint32_t type_bits, VkMemoryPropertyFlags required,
                            VkMemoryPropertyFlags preferred) {
    uint32_t fallback = UINT32_MAX;
    for (uint32_t i = 0; i < ctx.memory.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags flags = ctx.memory.memoryTypes[i].propertyFlags;
        if (!(type_bits & (1u << i)) || (flags & required) != required) {
            continue;
        }
        if ((flags & preferred) == preferred) {
            return i;
        }
        if (fallback == UINT32_MAX) {
            fallback = i;
        }
    }
    return fallback;
}

VulkanBuffer vulkan_buffer(VulkanContext& ctx, VkDeviceSize bytes, bool read_back) {
    const VulkanFunctions& vk = *ctx.vk;
    VulkanBuffer result;
    result.bytes = bytes == 0 ? 4 : bytes; // Vulkan has no empty buffers
    if (result.bytes > ctx.properties.limits.maxStorageBufferRange) {
        throw std::runtime_error("mensurflow: " + ctx.name + ": a buffer of " + std::to_string(result.bytes) +
                                 " bytes is larger than this GPU's storage buffer limit of " +
                                 std::to_string(ctx.properties.limits.maxStorageBufferRange));
    }

    VkBufferCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = result.bytes;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vulkan_check(vk.vkCreateBuffer(ctx.device, &info, nullptr, &result.buffer), ctx, "vkCreateBuffer");
    VkMemoryRequirements needs = {};
    vk.vkGetBufferMemoryRequirements(ctx.device, result.buffer, &needs);

    const VkMemoryPropertyFlags required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags preferred =
        read_back ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkMemoryAllocateInfo allocate = {};
    allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate.allocationSize = needs.size;
    allocate.memoryTypeIndex = memory_type(ctx, needs.memoryTypeBits, required, required | preferred);
    VkResult status = allocate.memoryTypeIndex == UINT32_MAX
                          ? VK_ERROR_OUT_OF_DEVICE_MEMORY
                          : vk.vkAllocateMemory(ctx.device, &allocate, nullptr, &result.memory);
    if (status != VK_SUCCESS) { // the preferred heap can be small (256 MB of ReBAR): try any host-visible one
        allocate.memoryTypeIndex = memory_type(ctx, needs.memoryTypeBits, required, required);
        status = allocate.memoryTypeIndex == UINT32_MAX
                     ? VK_ERROR_OUT_OF_DEVICE_MEMORY
                     : vk.vkAllocateMemory(ctx.device, &allocate, nullptr, &result.memory);
    }
    if (status != VK_SUCCESS) {
        vk.vkDestroyBuffer(ctx.device, result.buffer, nullptr);
    }
    vulkan_check(status, ctx, "vkAllocateMemory");
    vulkan_check(vk.vkBindBufferMemory(ctx.device, result.buffer, result.memory, 0), ctx, "vkBindBufferMemory");
    vulkan_check(vk.vkMapMemory(ctx.device, result.memory, 0, VK_WHOLE_SIZE, 0, &result.mapped), ctx, "vkMapMemory");
    return result;
}

void vulkan_free(VulkanContext& ctx, VulkanBuffer& buffer) {
    if (buffer.buffer != VK_NULL_HANDLE) {
        ctx.vk->vkDestroyBuffer(ctx.device, buffer.buffer, nullptr);
    }
    if (buffer.memory != VK_NULL_HANDLE) {
        ctx.vk->vkFreeMemory(ctx.device, buffer.memory, nullptr); // also unmaps
    }
    buffer = {};
}

// ---- device memory for src/runtime/memory.cpp: a storage's copy is a heap-allocated VulkanBuffer ----

void* vulkan_allocate(int index, size_t bytes, bool read_back) {
    return new VulkanBuffer(vulkan_buffer(vulkan_context(index), VkDeviceSize(bytes), read_back));
}

void vulkan_release(int index, void* buffer) {
    auto* b = static_cast<VulkanBuffer*>(buffer);
    vulkan_free(vulkan_context(index), *b);
    delete b;
}

// The memory is host-visible and coherent, so a transfer is a memcpy into or out of the mapping.
void vulkan_upload(void* buffer, const void* values, size_t bytes) {
    std::memcpy(static_cast<VulkanBuffer*>(buffer)->mapped, values, bytes);
}

void vulkan_download(const void* buffer, void* values, size_t bytes) {
    std::memcpy(values, static_cast<const VulkanBuffer*>(buffer)->mapped, bytes);
}

VulkanView vulkan_view(const VulkanContext& ctx, const Tensor& t, const char* op, const char* name) {
    int64_t last = t.offset; // the view's last element; strides are never negative
    for (size_t d = 0; d < t.shape.size(); ++d) {
        last += t.shape[d] > 0 ? (t.shape[d] - 1) * t.strides[d] : 0;
    }
    if (last >= int64_t(UINT32_MAX)) {
        throw std::invalid_argument(std::string("mensurflow: ") + op + ": " + name + " reaches element " +
                                    std::to_string(last) + "; the Vulkan kernels index at most 2^32");
    }
    VulkanView view;
    view.buffer = static_cast<const VulkanBuffer*>(device_buffer(t, vulkan(ctx.index)));
    view.offset = uint32_t(t.offset);
    for (int64_t s : t.strides) {
        view.strides.push_back(uint32_t(s));
    }
    return view;
}

const VulkanBuffer& vulkan_output(const VulkanContext& ctx, const Tensor& out) {
    return *static_cast<const VulkanBuffer*>(device_buffer(out, vulkan(ctx.index)));
}

const VulkanPipeline& vulkan_pipeline(VulkanContext& ctx, const VulkanShader& shader,
                                      const std::vector<uint32_t>& constants) {
    std::string key = shader.name;
    for (uint32_t c : constants) {
        key += "," + std::to_string(c);
    }
    auto found = ctx.pipelines.find(key);
    if (found != ctx.pipelines.end()) {
        return found->second;
    }

    const VulkanFunctions& vk = *ctx.vk;
    VulkanPipeline p;
    p.buffers = shader.buffers;
    p.push_bytes = shader.push_bytes;

    std::vector<VkDescriptorSetLayoutBinding> bindings(shader.buffers);
    for (uint32_t i = 0; i < shader.buffers; ++i) {
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo set_info = {};
    set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_info.bindingCount = shader.buffers;
    set_info.pBindings = bindings.data();
    vulkan_check(vk.vkCreateDescriptorSetLayout(ctx.device, &set_info, nullptr, &p.set_layout), ctx,
          "vkCreateDescriptorSetLayout");

    VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, shader.push_bytes};
    VkPipelineLayoutCreateInfo layout_info = {};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &p.set_layout;
    layout_info.pushConstantRangeCount = shader.push_bytes > 0 ? 1 : 0;
    layout_info.pPushConstantRanges = &range;
    vulkan_check(vk.vkCreatePipelineLayout(ctx.device, &layout_info, nullptr, &p.layout), ctx, "vkCreatePipelineLayout");

    VkShaderModuleCreateInfo module_info = {};
    module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    module_info.codeSize = shader.bytes;
    module_info.pCode = shader.code;
    VkShaderModule module = VK_NULL_HANDLE;
    vulkan_check(vk.vkCreateShaderModule(ctx.device, &module_info, nullptr, &module), ctx, "vkCreateShaderModule");

    std::vector<VkSpecializationMapEntry> entries(constants.size());
    for (uint32_t i = 0; i < constants.size(); ++i) {
        entries[i] = {i, i * uint32_t(sizeof(uint32_t)), sizeof(uint32_t)};
    }
    VkSpecializationInfo specialization = {uint32_t(entries.size()), entries.data(),
                                           constants.size() * sizeof(uint32_t), constants.data()};
    VkComputePipelineCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.stage.pSpecializationInfo = &specialization;
    info.layout = p.layout;
    const VkResult status = vk.vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &info, nullptr, &p.pipeline);
    vk.vkDestroyShaderModule(ctx.device, module, nullptr);
    vulkan_check(status, ctx, "vkCreateComputePipelines");
    return ctx.pipelines.emplace(key, p).first->second;
}

} // namespace mensurflow
