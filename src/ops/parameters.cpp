#include "ops/parameters.hpp"

#include "ops/ops.hpp"

#include <string>

namespace mensurflow {

std::vector<int> size_values(int min, int max) {
    std::vector<int> values;
    for (int v = 1; v <= max; v = v < 64 ? v * 2 : v + 32) {
        if (v >= min) {
            values.push_back(v);
        }
    }
    return values;
}

std::vector<int> range_values(int min, int max) {
    std::vector<int> values;
    for (int v = min; v <= max; ++v) {
        values.push_back(v);
    }
    return values;
}

bool on_cpu(DeviceKind kind) { return kind == DeviceKind::cpu; }
bool on_vulkan(DeviceKind kind) { return kind == DeviceKind::vulkan; }
bool on_metal_or_vulkan(DeviceKind kind) { return kind == DeviceKind::metal || kind == DeviceKind::vulkan; }
bool on_our_gpu(DeviceKind kind) {
    return kind == DeviceKind::metal || kind == DeviceKind::vulkan || kind == DeviceKind::cuda;
}

static std::string values_text(const std::vector<int>& values) {
    std::string text;
    for (int v : values) {
        text += (text.empty() ? "" : ", ") + std::to_string(v);
    }
    return text;
}

static std::string fixed_names(KernelParameters parameters) {
    std::string names;
    for (const KernelParameter& p : parameters) {
        if (p.value != 0) {
            names += (names.empty() ? "" : ", ") + std::string(p.name);
        }
    }
    return names;
}

// Every parameter the user set exists on this kind of device.

void check_kernel_parameters(const char* op, Device device, bool autotune,
                             KernelParameters parameters) {
    for (const KernelParameter& p : parameters) {
        if (p.value == 0) {
            continue;
        }
        bool allowed = false;
        for (int v : *p.allowed) {
            allowed |= v == p.value;
        }
        if (!allowed) {
            op_error(op, std::string(p.name) + " = " + std::to_string(p.value) +
                               " is not allowed; allowed values: " + values_text(*p.allowed) +
                               " (or 0: the library chooses)");
        }
        if (!p.applies(device.kind)) {
            op_error(op, std::string(p.name) + " exists on " + p.applies_on + ", not on " + name(device) +
                               (device.kind == DeviceKind::cuda || device.kind == DeviceKind::metal
                                    ? " (its vendor library chooses its own kernel parameters)"
                                    : ""));
        }
    }
    const std::string fixed = fixed_names(parameters);
    if (autotune && !fixed.empty()) {
        op_error(op, "autotune searches for the kernel parameters, so it cannot be combined with fixed " + fixed);
    }
}

bool any_set(KernelParameters parameters) {
    for (const KernelParameter& p : parameters) {
        if (p.value != 0) {
            return true;
        }
    }
    return false;
}

std::vector<Axis> axes_on(Device device, KernelParameters parameters) {
    std::vector<Axis> axes;
    for (const KernelParameter& p : parameters) {
        if (p.applies(device.kind)) {
            axes.push_back({p.name, *p.allowed});
        }
    }
    return axes;
}

bool wants_tuning(bool call_autotune, KernelParameters parameters) {
    return call_autotune || (tuning_options().autotune && !any_set(parameters));
}

} // namespace mensurflow
