// Compute pipelines: from embedded SPIR-V to something a stream can dispatch.
//
// A Vulkan compute pipeline needs a shader module, a descriptor-set layout (which buffers the
// shader sees), a pipeline layout (that set layout plus the push-constant range) and the pipeline
// itself, compiled with fixed specialization constants. All of that follows from three facts about
// a launch, so kernels never build any of it:
//
//   - the shader                    (a ShaderCode generated from shaders/*.comp at build time)
//   - how many buffers it binds     (binding i of set 0 is the launch's i-th argument)
//   - the size of its push constants (one struct, starting at offset 0)
//   - its specialization constants  (constant_id i takes the i-th value)
//
// PipelineRegistry creates a pipeline the first time a combination is launched and keeps it for
// the life of the device. Tuning a kernel's tile sizes therefore costs one compile per tried
// configuration, and nothing afterwards.
#pragma once

#include "backends/vulkan/core/handle.hpp"
#include "mensurflow/device.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

namespace mensurflow::vk {

// SPIR-V of one compute shader, embedded in the library (see the generated vulkan_shaders.hpp).
struct ShaderCode {
    const char* name;
    const std::uint32_t* words;
    std::size_t word_count;
};

struct PipelineKey {
    const ShaderCode* shader;
    std::uint32_t bindings;
    std::uint32_t push_bytes;
    std::vector<std::uint32_t> specialization;
};

inline bool operator<(const PipelineKey& a, const PipelineKey& b) {
    return std::tie(a.shader, a.bindings, a.push_bytes, a.specialization) <
           std::tie(b.shader, b.bindings, b.push_bytes, b.specialization);
}

struct ComputePipeline {
    DescriptorSetLayout set_layout; // declared in creation order, destroyed in reverse
    PipelineLayout layout;
    Pipeline pipeline;
    std::uint32_t bindings = 0;
    std::uint32_t push_bytes = 0;
};

class PipelineRegistry {
  public:
    // id: the device as mensurflow names it, for the trace span of a compile.
    PipelineRegistry(VkDevice device, mensurflow::Device id);
    PipelineRegistry(const PipelineRegistry&) = delete;
    PipelineRegistry& operator=(const PipelineRegistry&) = delete;

    // The pipeline for `key`, compiled on first use. Thread-safe; the reference stays valid for
    // the life of the registry.
    const ComputePipeline& get(const PipelineKey& key);

    std::size_t size() const;

  private:
    VkShaderModule module(const ShaderCode& shader);

    VkDevice device_;
    mensurflow::Device id_;
    PipelineCache cache_; // lets the driver reuse compiled code between similar pipelines
    mutable std::mutex mutex_;
    std::map<const ShaderCode*, ShaderModule> modules_;
    std::map<PipelineKey, std::unique_ptr<ComputePipeline>> pipelines_;
};

} // namespace mensurflow::vk
