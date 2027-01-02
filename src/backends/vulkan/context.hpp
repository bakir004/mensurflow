// The Vulkan objects every Vulkan op needs: the loader's functions, one logical device per GPU, buffers,
// compute pipelines, and a way to run a list of dispatches. A tensor's buffer on a GPU is a copy kept with
// its storage (src/runtime/memory.cpp), so it stays there between ops. Ops record dispatches without
// waiting (stream.cpp); the scheduler comes next (docs/FINAL_PLAN.md, layer 2).
#pragma once

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <mensurflow/tensor.hpp>

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace mensurflow {

// Every Vulkan function the backend calls, loaded through vkGetInstanceProcAddr.
#define MF_VULKAN_FUNCTIONS(X)                                                                                \
    X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) X(vkGetPhysicalDeviceMemoryProperties)    \
    X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkEnumerateDeviceExtensionProperties) X(vkCreateDevice)    \
    X(vkGetDeviceQueue) X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements)                \
    X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory) X(vkCreateShaderModule)         \
    X(vkDestroyShaderModule) X(vkCreateDescriptorSetLayout) X(vkCreatePipelineLayout)                        \
    X(vkCreateComputePipelines) X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool)                         \
    X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) X(vkCreateCommandPool) X(vkAllocateCommandBuffers) \
    X(vkFreeCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkCmdBindPipeline)               \
    X(vkCmdBindDescriptorSets) X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCmdPipelineBarrier)                \
    X(vkQueueSubmit) X(vkCreateFence) X(vkDestroyFence) X(vkWaitForFences) X(vkGetFenceStatus)                  \
    X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkCmdResetQueryPool) X(vkCmdWriteTimestamp)                  \
    X(vkGetQueryPoolResults) X(vkGetPhysicalDeviceFeatures2) X(vkGetPhysicalDeviceProperties2)

struct VulkanFunctions {
#define MF_VULKAN_MEMBER(name) PFN_##name name = nullptr;
    MF_VULKAN_FUNCTIONS(MF_VULKAN_MEMBER)
#undef MF_VULKAN_MEMBER
};

// The instance and the GPUs, in vkEnumeratePhysicalDevices() order without CPU-type devices, so vulkan:i
// is gpus[i]. Created once; `instance` is null when there is no loader or no instance could be created.
struct VulkanInstance {
    VkInstance instance = VK_NULL_HANDLE;
    VulkanFunctions vk;
    std::vector<VkPhysicalDevice> gpus;
};
const VulkanInstance& vulkan_instance();

// One storage buffer in host-visible, coherent memory, mapped for its whole life.
struct VulkanBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize bytes = 0;
};

// A compute shader as the ops declare it: SPIR-V words, its number of storage buffers (bindings 0..n-1)
// and the size of its push constants.
struct VulkanShader {
    const char* name;
    const uint32_t* code;
    size_t bytes;
    uint32_t buffers;
    uint32_t push_bytes;
};

// Our kernels (src/backends/kernels/) compiled for Vulkan, one entry per variant ("map_x0o3"), ending in a null
// name: the generated build/generated/vulkan_kernels.cpp (cmake/vulkan_kernels.cmake). int64 and bytes say
// whether the variant needs 64-bit integers or byte buffers (VulkanContext's flags of the same names).
struct VulkanKernelCode {
    const char* name;
    const uint32_t* words;
    size_t size;
    int int64, bytes;
};
extern const VulkanKernelCode vulkan_kernel_codes[];

struct VulkanPipeline {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    uint32_t buffers = 0;
    uint32_t push_bytes = 0;
};

// One vkCmdDispatch: the pipeline, its buffers in binding order, which of them it writes (bit b: binding
// b; the others it only reads, which the scheduler needs), its push constants and the group count. The
// op marks the tensors behind the buffers as used (mark_used), so their buffers outlive the dispatch.
struct VulkanDispatch {
    const VulkanPipeline* pipeline;
    std::vector<const VulkanBuffer*> buffers;
    uint32_t writes;
    std::vector<uint8_t> push;
    uint32_t groups[3];
};

template <class T>
std::vector<uint8_t> push_bytes(const T& value) {
    const auto* first = reinterpret_cast<const uint8_t*>(&value);
    return {first, first + sizeof(T)};
}

// One vkQueueSubmit: its command buffer, descriptor pool, fence and timestamps, and its batch number
// (src/runtime/memory.hpp).
struct VulkanSubmission {
    VkCommandBuffer commands = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool timestamps = VK_NULL_HANDLE; // 2 timestamps: before the first command, after the last
    uint64_t batch = 0;
};

struct VulkanContext {
    const VulkanFunctions* vk = nullptr;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties = {};
    VkPhysicalDeviceMemoryProperties memory = {};
    int index = 0;
    std::string name;            // "vulkan:0", for error messages
    uint32_t timestamp_bits = 0; // valid bits of the compute queue's timestamps; 0: it has none
    bool int64 = false;          // shaderInt64 is on: the kernels of i64 tensors run
    bool bytes = false;          // storageBuffer8BitAccess is on: the kernels of bool tensors run
    std::map<std::string, VulkanPipeline> pipelines; // by shader name and specialization constants
    std::mutex lock;                                 // one op, submission or flush at a time per device

    // The stream (stream.cpp): dispatches recorded but not yet submitted, and submissions the GPU may
    // still be running, oldest first.
    std::vector<VulkanDispatch> pending;
    std::deque<VulkanSubmission> in_flight;
};

// The context of vulkan:index, created on first use. Throws std::runtime_error if the device cannot be
// opened.
VulkanContext& vulkan_context(int index);

// `read_back` buffers prefer host-cached memory (reading uncached memory from the CPU is very slow on
// some GPUs); the others prefer device-local memory where it is also host-visible (unified memory, ReBAR).
VulkanBuffer vulkan_buffer(VulkanContext& ctx, VkDeviceSize bytes, bool read_back);
void vulkan_free(VulkanContext& ctx, VulkanBuffer& buffer);

// A tensor as a shader reads it: its storage's buffer on this GPU (uploaded on first use), and element
// (i, j, ...) at offset + i*strides[0] + j*strides[1] + ... Throws std::invalid_argument when the view's
// last element does not fit the 32-bit indices the shaders use.
struct VulkanView {
    const VulkanBuffer* buffer;
    uint32_t offset;
    std::vector<uint32_t> strides;
};
VulkanView vulkan_view(const VulkanContext& ctx, const Tensor& t, const char* op, const char* name);

// The buffer of a tensor made by device_empty on this GPU (an op's output).
const VulkanBuffer& vulkan_output(const VulkanContext& ctx, const Tensor& out);

// The pipeline of a shader with these specialization constants (constant_id i = constants[i]), compiled
// on first use and cached. Call it with ctx.lock held.
const VulkanPipeline& vulkan_pipeline(VulkanContext& ctx, const VulkanShader& shader,
                                      const std::vector<uint32_t>& constants);

// Records a dispatch on the device's stream and returns without waiting (stream.cpp). It runs after every
// earlier dispatch it depends on, through the buffers both use; with the scheduler off, after every earlier
// dispatch. Call it with ctx.lock held.
void vulkan_enqueue(VulkanContext& ctx, VulkanDispatch dispatch);

// Throws std::runtime_error naming the call when a Vulkan call failed.
void vulkan_check(VkResult result, const VulkanContext& ctx, const char* what);

} // namespace mensurflow
