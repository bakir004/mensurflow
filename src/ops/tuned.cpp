#include "ops/tuned.hpp"

#include <mensurflow/tuning.hpp>

#include "backends/cpu/backend.hpp"
#include "ops/ops.hpp"
#include "ops/parameters.hpp"
#include "tensor/tensor.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace mensurflow {

// Open scopes on this thread: inside one, the outermost op has already chosen the parameters.
static thread_local int open_scopes = 0;

static const std::vector<int>& thread_values() {
    static const std::vector<int> values = range_values(1, cpu_threads());
    return values;
}

static const std::vector<int> toggle_values = {int(Toggle::off), int(Toggle::on)};
static const std::vector<int> block_values = {32, 64, 128, 256, 512, 1024}; // powers of two: the tree halves them
static const std::vector<int> item_values = {1, 2, 4, 8, 16, 32, 64};

static bool nowhere(DeviceKind) { return false; }

// Kernel's four parameters; those the op does not read exist nowhere, so setting one is an error.
static std::array<KernelParameter, 4> parameters_of(const Kernel& how, KernelUse use) {
    return {{
        {"threads", how.threads, &thread_values(), use.threads ? on_cpu : nowhere, use.threads ? "cpu" : "no device"},
        {"simd", int(how.simd), &toggle_values, use.simd ? on_cpu : nowhere, use.simd ? "cpu" : "no device"},
        {"block", how.block, &block_values, use.gpu ? on_our_gpu : nowhere, use.gpu ? "metal, vulkan, cuda" : "no device"},
        {"items", how.items, &item_values, use.gpu ? on_our_gpu : nowhere, use.gpu ? "metal, vulkan, cuda" : "no device"},
    }};
}

static void set_parameter(Kernel& how, const std::string& name, int value) {
    if (name == "threads") {
        how.threads = value;
    } else if (name == "simd") {
        how.simd = Toggle(value);
    } else if (name == "block") {
        how.block = value;
    } else if (name == "items") {
        how.items = value;
    }
}

UserParams shape_params(const std::vector<Tensor>& inputs) {
    UserParams user;
    for (size_t i = 0; i < inputs.size(); ++i) {
        // a..z, then x26_, x27_, ...: a letter past z would be a byte that is not text (concat of 64 inputs).
        const std::string letter = i < 26 ? std::string(1, char('a' + i)) : "x" + std::to_string(i) + "_";
        const Tensor& t = inputs[i];
        if (!t.storage) {
            user.push_back({letter + "r", -1, false}); // absent: a different call from a present input
            continue;
        }
        for (size_t d = 0; d < t.shape.size(); ++d) {
            user.push_back({letter + std::to_string(d), t.shape[d], true});
        }
        if (t.shape.empty()) {
            user.push_back({letter + "r", 0, false}); // a scalar: rank 0
        }
        if (t.dtype != DType::f32) {
            user.push_back({letter + "t", int64_t(t.dtype), false});
        }
    }
    return user;
}

// Like choose_device: the requested device, else the first input's, else the CPU.
static Device device_for(const char* op, Device requested, const std::vector<Tensor>& inputs) {
    if (requested.kind != DeviceKind::automatic) {
        return choose_device(op, requested, {});
    }
    for (const Tensor& t : inputs) {
        if (t.storage) {
            return device_of(t);
        }
    }
    return cpu();
}

TunedScope::TunedScope(const char* op, KernelUse use, const Kernel& requested, std::vector<Tensor> inputs,
                       UserParams options, const Rerun& rerun)
    : how(requested) {
    if (open_scopes > 0) {
        ++open_scopes;
        return; // inside another op, which checked and chose the parameters for the whole call
    }
    const Device device = device_for(op, requested.device, inputs);
    const std::array<KernelParameter, 4> parameters = parameters_of(requested, use);
    for (const KernelParameter& p : parameters) {
        if (p.value != 0 && p.applies == nowhere) {
            op_error(op, std::string("has no ") + p.name + " parameter: its kernels do not read it");
        }
    }
    check_kernel_parameters(op, device, requested.autotune, parameters);
    if (any_set(parameters)) {
        ++open_scopes; // chosen by hand
        return;
    }
    const TuningSwitches switches = tuning_switches();
    if (!switches.file && !requested.autotune && !switches.autotune) {
        ++open_scopes; // no tuning file: the kernels' defaults
        return;
    }
    UserParams user = shape_params(inputs);
    user.insert(user.end(), options.begin(), options.end());
    const Tunable call = {
        op,
        std::move(user),
        [use](Device d) { return axes_on(d, parameters_of({}, use)); },
        [inputs, rerun](Device d) -> Runner {
            std::vector<Tensor> moved;
            for (const Tensor& t : inputs) {
                try {
                    moved.push_back(t.storage ? to(t, d) : t);
                } catch (const std::exception& e) {
                    throw std::runtime_error(e.what()); // the inputs cannot go there: no kernel on d
                }
            }
            return [moved, rerun, d](const KernelValues& values) {
                Kernel point;
                point.device = d;
                for (const auto& [name, value] : values) {
                    set_parameter(point, name, value);
                }
                rerun(moved, point);
                synchronize(d);
            };
        },
    };
    // On auto every device is searched, unless the op has no GPU kernel (then only the CPU has a point).
    const bool all_devices = requested.device.kind == DeviceKind::automatic && use.gpu;
    for (const auto& [name, value] : tuned_values(call, device, wants_tuning(requested.autotune, parameters), all_devices)) {
        set_parameter(how, name, value);
    }
    how.autotune = false;
    ++open_scopes; // last: if anything above throws, no destructor runs, so nothing may be counted yet
}

TunedScope::~TunedScope() { --open_scopes; }

Device best_device_for(const std::string& op, const std::vector<Shape>& inputs) {
    std::vector<Tensor> shaped;
    for (const Shape& s : inputs) {
        Tensor t;
        t.storage = std::make_shared<Storage>(); // only its shape is read
        t.shape = s;
        shaped.push_back(t);
    }
    return tuned_device(op, shape_params(shaped), true);
}

} // namespace mensurflow
