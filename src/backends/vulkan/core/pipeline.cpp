// Lazy creation of compute pipelines (see pipeline.hpp).
#include "backends/vulkan/core/pipeline.hpp"

#include "mensurflow/trace.hpp"

#include <string>

namespace mensurflow::vk {

PipelineRegistry::PipelineRegistry(VkDevice device, mensurflow::Device id)
    : device_(device), id_(id) {
    auto info = make<VkPipelineCacheCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO);
    VkPipelineCache cache = VK_NULL_HANDLE;
    check(vkCreatePipelineCache(device_, &info, nullptr, &cache), "vkCreatePipelineCache");
    cache_ = PipelineCache(device_, cache);
}

VkShaderModule PipelineRegistry::module(const ShaderCode& shader) {
    auto found = modules_.find(&shader);
    if (found != modules_.end()) {
        return found->second.get();
    }
    auto info = make<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    info.codeSize = shader.word_count * sizeof(std::uint32_t);
    info.pCode = shader.words;
    VkShaderModule module = VK_NULL_HANDLE;
    check(vkCreateShaderModule(device_, &info, nullptr, &module),
          (std::string("vkCreateShaderModule(") + shader.name + ")").c_str());
    return modules_.emplace(&shader, ShaderModule(device_, module)).first->second.get();
}

const ComputePipeline& PipelineRegistry::get(const PipelineKey& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = pipelines_.find(key);
    if (found != pipelines_.end()) {
        return *found->second;
    }

    // A miss: the driver compiles SPIR-V to the GPU's own code. Only the first launch of each shader
    // and constant set pays this, so it shows up once in a trace.
    MENSURFLOW_TRACE("vk::compile pipeline", id_);
    MENSURFLOW_TRACE_DETAIL([&] {
        std::string text = std::string(key.shader->name) + ", constants {";
        for (std::size_t i = 0; i < key.specialization.size(); ++i) {
            text += (i ? ", " : "") + std::to_string(key.specialization[i]);
        }
        return text + "}, " + std::to_string(key.bindings) + " buffers, " +
               std::to_string(key.push_bytes) + " push-constant bytes";
    }());
    auto entry = std::make_unique<ComputePipeline>();
    entry->bindings = key.bindings;
    entry->push_bytes = key.push_bytes;

    // Set 0: binding i is a storage buffer, visible to the compute stage.
    std::vector<VkDescriptorSetLayoutBinding> bindings(key.bindings);
    for (std::uint32_t i = 0; i < key.bindings; ++i) {
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                       nullptr};
    }
    auto set_info =
        make<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    set_info.bindingCount = key.bindings;
    set_info.pBindings = bindings.data();
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    check(vkCreateDescriptorSetLayout(device_, &set_info, nullptr, &set_layout),
          "vkCreateDescriptorSetLayout");
    entry->set_layout = DescriptorSetLayout(device_, set_layout);

    // The push constants are one block at offset 0.
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, key.push_bytes};
    auto layout_info =
        make<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &set_layout;
    layout_info.pushConstantRangeCount = key.push_bytes > 0 ? 1 : 0;
    layout_info.pPushConstantRanges = &range;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    check(vkCreatePipelineLayout(device_, &layout_info, nullptr, &layout),
          "vkCreatePipelineLayout");
    entry->layout = PipelineLayout(device_, layout);

    // constant_id i <- specialization[i], each a 32-bit value.
    std::vector<VkSpecializationMapEntry> map(key.specialization.size());
    for (std::uint32_t i = 0; i < map.size(); ++i) {
        map[i] = {i, i * static_cast<std::uint32_t>(sizeof(std::uint32_t)), sizeof(std::uint32_t)};
    }
    VkSpecializationInfo specialization{};
    specialization.mapEntryCount = static_cast<std::uint32_t>(map.size());
    specialization.pMapEntries = map.data();
    specialization.dataSize = key.specialization.size() * sizeof(std::uint32_t);
    specialization.pData = key.specialization.data();

    auto info = make<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module(*key.shader);
    info.stage.pName = "main";
    info.stage.pSpecializationInfo = map.empty() ? nullptr : &specialization;
    info.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    check(vkCreateComputePipelines(device_, cache_.get(), 1, &info, nullptr, &pipeline),
          (std::string("vkCreateComputePipelines(") + key.shader->name + ")").c_str());
    entry->pipeline = Pipeline(device_, pipeline);

    return *pipelines_.emplace(key, std::move(entry)).first->second;
}

std::size_t PipelineRegistry::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return pipelines_.size();
}

} // namespace mensurflow::vk
