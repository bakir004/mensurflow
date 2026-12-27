// The Vulkan backend: the detail::Backend the registry sees. It only connects the library's
// interface to the pieces in core/ (devices, buffers, streams) and registers the kernels in ops/.
// Compiled when CMake finds the Vulkan headers and glslc (MENSURFLOW_HAS_VULKAN); at run time it
// reports no devices when there is no Vulkan driver, so the same binary runs everywhere.
#include "backends/backend.hpp"
#include "backends/vulkan/core/device.hpp"
#include "backends/vulkan/ops/ops.hpp"

#include "core/dispatcher.hpp"
#include "core/registry.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <vector>

namespace mensurflow::detail {

namespace {

static_assert(sizeof(void*) == sizeof(VkBuffer), "Buffer::native() holds a VkBuffer as a pointer");

class VulkanBackend final : public Backend {
  public:
    VulkanBackend() {
        // Missing Vulkan is normal (no driver, no GPU): the backend then has no devices. Set
        // MENSURFLOW_VULKAN_VERBOSE=1 to see why.
        const bool verbose = std::getenv("MENSURFLOW_VULKAN_VERBOSE") != nullptr;
        try {
            instance_ = std::make_unique<vk::Instance>();
        } catch (const std::exception& e) {
            if (verbose) {
                std::fprintf(stderr, "mensurflow: Vulkan unavailable: %s\n", e.what());
            }
            return;
        }
        for (const auto& physical : instance_->devices()) {
            try {
                devices_.push_back(std::make_unique<vk::Device>(*instance_, physical,
                                                                static_cast<int>(devices_.size())));
            } catch (const std::exception& e) {
                if (verbose) {
                    std::fprintf(stderr, "mensurflow: skipping a Vulkan device: %s\n", e.what());
                }
            }
        }
    }

    DeviceType type() const override { return DeviceType::Vulkan; }

    int device_count() const override { return static_cast<int>(devices_.size()); }

    DeviceInfo info(int index) const override {
        const vk::DeviceCaps& caps = devices_.at(static_cast<std::size_t>(index))->caps();
        return {caps.name, caps.memory_bytes};
    }

    std::shared_ptr<Buffer> allocate(int index, std::size_t bytes) override {
        return devices_.at(static_cast<std::size_t>(index))->allocate(bytes);
    }

    Stream& stream(int index) override {
        return devices_.at(static_cast<std::size_t>(index))->stream();
    }

    MemoryStats memory_stats(int index) const override {
        const vk::MemoryPool& pool = devices_.at(static_cast<std::size_t>(index))->memory();
        return pool.tensors().snapshot(pool.stats().cached_bytes);
    }

    void reset_memory_stats(int index) override {
        devices_.at(static_cast<std::size_t>(index))->memory().tensors().reset();
    }

    void register_kernels(Dispatcher& dispatcher) override {
        vk::register_matmul(dispatcher, smallest_limits());
        vk::register_level1(dispatcher);
        vk::register_level2(dispatcher);
    }

  private:
    // A tuned setting must run on every device, so kernels are registered with the smallest limits.
    vk::DeviceCaps smallest_limits() const {
        vk::DeviceCaps out = devices_.front()->caps();
        for (const auto& device : devices_) {
            const vk::DeviceCaps& c = device->caps();
            out.max_workgroup_invocations =
                std::min(out.max_workgroup_invocations, c.max_workgroup_invocations);
            out.max_shared_memory = std::min(out.max_shared_memory, c.max_shared_memory);
            out.max_push_constants = std::min(out.max_push_constants, c.max_push_constants);
            for (int i = 0; i < 3; ++i) {
                out.max_workgroup_size[i] =
                    std::min(out.max_workgroup_size[i], c.max_workgroup_size[i]);
                out.max_group_count[i] = std::min(out.max_group_count[i], c.max_group_count[i]);
            }
        }
        return out;
    }

    // Declared first, destroyed last: devices must go before the instance.
    std::unique_ptr<vk::Instance> instance_;
    std::vector<std::unique_ptr<vk::Device>> devices_;
};

} // namespace

void register_vulkan_backend(Registry& registry) {
    registry.add(std::make_unique<VulkanBackend>());
}

} // namespace mensurflow::detail
