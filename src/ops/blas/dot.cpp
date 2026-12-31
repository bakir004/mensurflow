#include "blas.hpp"

#include <mensurflow/elementwise.hpp>
#include <mensurflow/reduction.hpp>

#include "backends/cpu/backend.hpp"
#include "backends/cuda/backend.hpp"
#if MENSURFLOW_HAS_METAL
#include "backends/metal/backend.hpp"
#endif
#if MENSURFLOW_HAS_VULKAN
#include "backends/vulkan/backend.hpp"
#endif

#include <array>
#include <stdexcept>
#include <string>

namespace mensurflow {

// The kernel parameters, with the values the call set and the values each may take.
static std::array<KernelParameter, 4> dot_parameters(const DotKernel& how) {
    static const std::vector<int> threads = range_values(1, cpu_threads()), toggle = {int(Toggle::off), int(Toggle::on)},
                                  block = size_values(1, 1024), items = size_values(1, 256);
    return {{
        {"threads", how.threads, &threads, on_cpu, "cpu"},
        {"simd", int(how.simd), &toggle, on_cpu, "cpu"},
        {"block", how.block, &block, on_vulkan, "vulkan"},
        {"items", how.items, &items, on_vulkan, "vulkan"},
    }};
}

static void set_parameter(DotKernel& how, const std::string& name, int value) {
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

// The user parameters: the length, and whether both vectors are contiguous.
static UserParams dot_user(int64_t n, bool unit) { return {{"n", n, true}, {"unit", unit ? 1 : 0, false}}; }

Device dot_device(int64_t n) { return tuned_device("dot", dot_user(n, true)); }

Tensor dot(const Tensor& x, const Tensor& y, DotKernel how) {
    const char* op = "dot";
    require_rank(op, "x", x, 1);
    require_rank(op, "y", y, 1);
    if (x.shape[0] != y.shape[0]) {
        blas_error(op, "x has " + std::to_string(x.shape[0]) + " elements but y has " + std::to_string(y.shape[0]));
    }

    const auto parameters = dot_parameters(how);
    const Device device = choose_device(op, how.device, {{"x", &x}, {"y", &y}});
    check_kernel_parameters(op, device, how.autotune, parameters);
    require_inputs_on(op, device, {{"x", &x}, {"y", &y}});

    // Unset parameters come from the tuning file, searched first if this call tunes. A point is measured by
    // calling dot itself with that point fixed, on copies of x and y the tuner moved to the device.
    if (!any_set(parameters)) {
        const Tunable call = {
            "dot",
            dot_user(x.shape[0], x.strides[0] == 1 && y.strides[0] == 1),
            [](Device d) { return axes_on(d, dot_parameters({})); },
            [&x, &y](Device d) -> Runner {
                const Tensor xd = to(x, d), yd = to(y, d);
                return [xd, yd, d](const KernelValues& values) {
                    DotKernel point = {.device = d};
                    for (const auto& [name, value] : values) {
                        set_parameter(point, name, value);
                    }
                    dot(xd, yd, point);
                    synchronize(d);
                };
            },
        };
        const bool all_devices = how.device.kind == DeviceKind::automatic;
        for (const auto& [name, value] : tuned_values(call, device, wants_tuning(how.autotune, parameters), all_devices)) {
            set_parameter(how, name, value);
        }
    }
    how.device = device; // the backends run on how.device

    switch (device.kind) {
    case DeviceKind::cpu:
        return cpu_dot(x, y, how);
    case DeviceKind::metal:
    {
        // MPS has no reduction, and dot as a [1, n]·[n, 1] matrix product ran about 2000x slower than the
        // CPU, so Metal runs our own kernels: the products, then the tree reduction of sum.
        Kernel k;
        k.device = device;
        return sum(mul(x, y, k), {}, false, k);
    }
    case DeviceKind::vulkan:
#if MENSURFLOW_HAS_VULKAN
        return vulkan_dot(x, y, how);
#endif
    case DeviceKind::cuda:
        return cuda_dot(x, y, how);
    case DeviceKind::automatic: // choose_device never returns auto
        break;
    }
    not_implemented(op, device);
}

} // namespace mensurflow
