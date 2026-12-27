// Device detection and the default-device policy. Kept apart from device.cpp, which has no
// backend dependencies.
#include "mensurflow/device.hpp"

#include "core/registry.hpp"

#include <atomic>
#include <cstdlib>
#include <string>
#include <stdexcept>

namespace mensurflow {

std::vector<Device> list_devices() { return detail::Registry::instance().devices(); }

StreamStats stream_stats(Device device) {
    return detail::Registry::instance().get(device).stream(device.index).counters();
}

MemoryStats memory_stats(Device device) {
    return detail::Registry::instance().get(device).memory_stats(device.index);
}

void reset_memory_stats(Device device) {
    detail::Registry::instance().get(device).reset_memory_stats(device.index);
}

namespace {
std::atomic<GpuSchedule>& schedule_storage() {
    static std::atomic<GpuSchedule> schedule{[] {
        const char* value = std::getenv("MENSURFLOW_VULKAN_SCHEDULE");
        return value != nullptr && std::string(value) == "serial" ? GpuSchedule::Serial
                                                                  : GpuSchedule::Levels;
    }()};
    return schedule;
}
} // namespace

void set_gpu_schedule(GpuSchedule schedule) { schedule_storage() = schedule; }

GpuSchedule gpu_schedule() { return schedule_storage().load(std::memory_order_relaxed); }

const char* gpu_schedule_name(GpuSchedule schedule) {
    return schedule == GpuSchedule::Serial ? "serial" : "levels";
}

void synchronize(Device device) {
    detail::Registry::instance().get(device).stream(device.index).synchronize();
}

bool device_available(Device device) {
    const auto devices = list_devices();
    for (Device d : devices) {
        if (d == device) {
            return true;
        }
    }
    return false;
}

Device default_device() {
    if (const char* env = std::getenv("MENSURFLOW_DEVICE")) {
        const Device wanted = parse_device(env);
        if (!device_available(wanted)) {
            throw std::runtime_error("MENSURFLOW_DEVICE=" + std::string(env) + " is not available");
        }
        return wanted;
    }
    // Vendor libraries first, CPU last. This only checks that a device exists, not that it is
    // faster for a given op.
    for (DeviceType type : {DeviceType::CUDA, DeviceType::Metal, DeviceType::Vulkan}) {
        if (device_available({type, 0})) {
            return {type, 0};
        }
    }
    return {DeviceType::CPU, 0};
}

} // namespace mensurflow
