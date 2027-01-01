#include "device.hpp"

#include <mensurflow/tuning.hpp>

#include "backends/cpu/backend.hpp"
#include "backends/cuda/backend.hpp"
#if MENSURFLOW_HAS_METAL
#include "backends/metal/backend.hpp"
#endif
#if MENSURFLOW_HAS_VULKAN
#include "backends/vulkan/backend.hpp"
#endif

#if defined(_WIN32)
#include <windows.h> // NOMINMAX and WIN32_LEAN_AND_MEAN come from the build
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace mensurflow {

Device auto_device() { return {}; }
Device cpu() { return {.kind = DeviceKind::cpu, .index = 0}; }
Device cuda(int index) { return {.kind = DeviceKind::cuda, .index = index}; }

Device metal(int index) { return {.kind = DeviceKind::metal, .index = index}; }
Device vulkan(int index) { return {.kind = DeviceKind::vulkan, .index = index}; }

const char* kind_name(DeviceKind kind) {
    switch (kind) {
    case DeviceKind::automatic:
        return "auto";
    case DeviceKind::cuda:
        return "cuda";
    case DeviceKind::metal:
        return "metal";
    case DeviceKind::vulkan:
        return "vulkan";
    case DeviceKind::cpu:
        return "cpu";
    }
    return "unknown";
}

std::string to_string(Device device) { return name(device); }
bool device_available(Device device) { return is_available(device); }

std::string name(Device device) {
    if (device.kind == DeviceKind::automatic || device.kind == DeviceKind::cpu) {
        return kind_name(device.kind); // auto and cpu have no index
    }
    return std::string(kind_name(device.kind)) + ":" + std::to_string(device.index);
}

Device gpu(int index) {
    std::vector<Device> gpus;
    for (Device d : list_devices()) { // best first: cuda, metal, vulkan, cpu
        if (d.kind != DeviceKind::cpu) {
            gpus.push_back(d);
        }
    }
    if (index >= 0 && index < int(gpus.size())) {
        return gpus[size_t(index)];
    }
    std::string listed;
    for (size_t i = 0; i < gpus.size(); ++i) {
        listed += (i ? ", " : "") + std::string("gpu(") + std::to_string(i) + ") = " + name(gpus[i]);
    }
    throw std::invalid_argument("mensurflow: gpu(" + std::to_string(index) + "): " +
                                (gpus.empty() ? std::string("this machine has no GPU") : "this machine has " + listed));
}

Device parse_device(const std::string& text) {
    const size_t colon = text.find(':');
    const std::string kind = text.substr(0, colon);
    int index = 0;
    if (colon != std::string::npos) {
        const std::string digits = text.substr(colon + 1);
        char* end = nullptr;
        const long value = digits.empty() ? -1 : std::strtol(digits.c_str(), &end, 10);
        if (value < 0 || *end != '\0' || value > 1024) {
            throw std::invalid_argument("mensurflow: bad device index in \"" + text + "\"");
        }
        index = int(value);
    }
    for (DeviceKind k : {DeviceKind::cuda, DeviceKind::metal, DeviceKind::vulkan}) {
        if (kind == kind_name(k)) {
            return {.kind = k, .index = index};
        }
    }
    if (kind == "cpu" && index == 0) {
        return cpu();
    }
    if (kind == "gpu") {
        return gpu(index);
    }
    if (kind == "auto" && colon == std::string::npos) {
        return auto_device();
    }
    throw std::invalid_argument("mensurflow: unknown device \"" + text +
                                "\"; expected auto, cpu, gpu[:i], cuda[:i], metal[:i] or vulkan[:i]");
}

void* open_library(std::initializer_list<const char*> names) {
    for (const char* name : names) {
#if defined(_WIN32)
        void* library = reinterpret_cast<void*>(LoadLibraryA(name));
#else
        void* library = dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
        if (library) {
            return library;
        }
    }
    return nullptr;
}

void* find_symbol(void* library, const char* name) {
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name));
#else
    return dlsym(library, name);
#endif
}

// The hardware names of every device of one kind, detected on first use and kept: creating a CUDA
// context or a Vulkan instance takes milliseconds, and the answer does not change while we run.
// A backend that is not built has no devices.
static const std::vector<std::string>& detected(DeviceKind kind) {
    static const std::vector<std::string> nothing;
    switch (kind) {
    case DeviceKind::automatic:
        return nothing;
    case DeviceKind::cuda: {
        static const std::vector<std::string> names = cuda_detect();
        return names;
    }
    case DeviceKind::metal: {
#if MENSURFLOW_HAS_METAL
        static const std::vector<std::string> names = metal_detect();
        return names;
#else
        return nothing;
#endif
    }
    case DeviceKind::vulkan: {
#if MENSURFLOW_HAS_VULKAN
        static const std::vector<std::string> names = vulkan_detect();
        return names;
#else
        return nothing;
#endif
    }
    case DeviceKind::cpu: {
        static const std::vector<std::string> names = {cpu_name()};
        return names;
    }
    }
    return nothing;
}

int device_count(DeviceKind kind) { return int(detected(kind).size()); }

std::vector<Device> list_devices() {
    std::vector<Device> devices;
    for (DeviceKind kind : {DeviceKind::cuda, DeviceKind::metal, DeviceKind::vulkan, DeviceKind::cpu}) {
        const int count = device_count(kind);
        for (int i = 0; i < count; ++i) {
            devices.push_back({.kind = kind, .index = i});
        }
    }
    return devices;
}

bool is_available(Device device) {
    return device.kind != DeviceKind::automatic && device.index >= 0 &&
           device.index < device_count(device.kind);
}

std::string description(Device device) {
    if (!is_available(device)) {
        throw std::invalid_argument("mensurflow: description() of " + name(device) + ", which is not available");
    }
    const std::string& hardware = detected(device.kind)[size_t(device.index)];
    if (device.kind == DeviceKind::cpu) {
        return hardware + ", " + std::to_string(cpu_threads()) + " threads";
    }
    return hardware;
}

Device best_device() { return list_devices().front(); } // the CPU is always there

// Auto until set_default_device() or init() sets it.
static Device chosen_default = {};

Device default_device() { return chosen_default; }

void set_default_device(Device device) {
    if (device.kind != DeviceKind::automatic && !is_available(device)) {
        std::string available;
        for (Device d : list_devices()) {
            available += (available.empty() ? "" : ", ") + name(d);
        }
        throw std::invalid_argument("mensurflow: device " + name(device) +
                                    " is not available; this machine has: " + available);
    }
    chosen_default = device;
}

void init(int argc, char** argv) {
    const std::string flag = "--device";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == flag) {
            if (i + 1 >= argc) {
                throw std::invalid_argument("mensurflow: --device needs a value, e.g. --device cpu");
            }
            set_default_device(parse_device(argv[++i]));
        } else if (arg.rfind(flag + "=", 0) == 0) {
            set_default_device(parse_device(arg.substr(flag.size() + 1)));
        } else if (arg == "--autotune") {
            TuneOptions options = tuning_options();
            options.autotune = true;
            configure_tuning(options);
        } else if ((arg == "--tune-method" || arg == "--tune-runs" || arg == "--tune-points" || arg == "--tune-seconds" ||
                    arg == "--tuning-file") &&
                   i + 1 < argc) {
            TuneOptions options = tuning_options();
            const std::string value = argv[++i];
            if (arg == "--tune-method") {
                const char* names[] = {"systematic", "random", "genetic", "annealing"};
                int found = -1;
                for (int m = 0; m < 4; ++m) {
                    found = value == names[m] ? m : found;
                }
                if (found < 0) {
                    throw std::invalid_argument("mensurflow: --tune-method is systematic, random, genetic or annealing, not " + value);
                }
                options.method = TuneMethod(found);
            } else if (arg == "--tune-runs") {
                options.runs_per_point = std::max(1, std::stoi(value));
            } else if (arg == "--tune-points") {
                options.max_points = std::stoi(value);
            } else if (arg == "--tune-seconds") {
                options.max_seconds = std::stod(value);
            } else {
                options.file = value;
            }
            configure_tuning(options);
        } else if (arg == "--no-schedule" || arg == "--no-reuse") {
            DeviceOptions options = device_options(auto_device());
            (arg == "--no-schedule" ? options.schedule : options.reuse_buffers) = false;
            configure(auto_device(), options);
        }
    }
}

} // namespace mensurflow
