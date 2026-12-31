// Waiting for a device. See stream.hpp.
#include "runtime/stream.hpp"

#include "backends/gpu.hpp"

#include "backends/cuda/backend.hpp"
#if MENSURFLOW_HAS_METAL
#include "backends/metal/backend.hpp"
#endif
#if MENSURFLOW_HAS_VULKAN
#include "backends/vulkan/backend.hpp"
#endif

#include <map>
#include <mutex>
#include <utility>

namespace mensurflow {

// The options of every device: one for all, then per device. Never destroyed, like the contexts.
static std::mutex& options_lock = *new std::mutex;
static DeviceOptions& all_options = *new DeviceOptions;
static std::map<std::pair<int, int>, DeviceOptions>& own_options = *new std::map<std::pair<int, int>, DeviceOptions>;

void configure(Device device, DeviceOptions options) {
    std::lock_guard<std::mutex> guard(options_lock);
    if (device.kind == DeviceKind::automatic) {
        all_options = options;
        own_options.clear();
    } else {
        own_options[{int(device.kind), device.index}] = options;
    }
}

DeviceOptions device_options(Device device) {
    std::lock_guard<std::mutex> guard(options_lock);
    const auto found = own_options.find({int(device.kind), device.index});
    return found == own_options.end() ? all_options : found->second;
}

void flush(Device device) {
    switch (device.kind) {
    case DeviceKind::vulkan:
#if MENSURFLOW_HAS_VULKAN
        return vulkan_flush(device.index);
#endif
    case DeviceKind::metal:
#if MENSURFLOW_HAS_METAL
        return metal_flush(device.index);
#endif
    case DeviceKind::cuda:
        return cuda_flush(device.index);
    case DeviceKind::cpu:
    case DeviceKind::automatic:
        return;
    }
}

void synchronize(Device device) {
    if (device.kind != DeviceKind::automatic) {
        flush(device);
        return gpu_check_errors(device);
    }
    for (Device d : list_devices()) {
        flush(d);
        gpu_check_errors(d);
    }
}

} // namespace mensurflow
