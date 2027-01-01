// Kernel parameters (docs/FINAL_PLAN.md, layer 3: "Discrete, predefined values"), shared by every op: the
// BLAS ops' own structs (DotKernel, GemmKernel) and the Kernel of every other op (src/ops/tuned.hpp).
#pragma once

#include <mensurflow/device.hpp>

#include "tuning/tuning.hpp"

#include <span>
#include <vector>

namespace mensurflow {

// The allowed values of a size parameter in [min, max]: powers of two up to 64, then steps of 32
// (1, 2, 4, 8, 16, 32, 64, 96, 128, 160, ...). Non-powers of two such as 96 can be the best tile.
std::vector<int> size_values(int min, int max);
std::vector<int> range_values(int min, int max); // every integer in [min, max], e.g. CPU thread counts

// One kernel parameter of a call: the value the user set (0 = the library chooses), the values the op
// allows, and the devices where it exists. A kernel may still reject a combination (e.g. a tile that does
// not fit in shared memory); those limits depend on the device and are checked by the kernel itself.
// Built on every call, so it allocates nothing: the allowed values are constants of the op, made once.
struct KernelParameter {
    const char* name;
    int value;
    const std::vector<int>* allowed;
    bool (*applies)(DeviceKind kind);
    const char* applies_on; // the same devices in words, for errors: "cpu", "vulkan"
};

bool on_cpu(DeviceKind kind);
bool on_vulkan(DeviceKind kind);
bool on_metal_or_vulkan(DeviceKind kind); // our own BLAS kernels (dot), where there is no vendor one
bool on_our_gpu(DeviceKind kind); // Metal, Vulkan, CUDA: where the map and reduce kernels are ours

using KernelParameters = std::span<const KernelParameter>; // an op's parameters, e.g. a std::array of them

// Each set value is allowed and exists on `device`, and autotune is not combined with fixed values.
void check_kernel_parameters(const char* op, Device device, bool autotune,
                             KernelParameters parameters);

bool any_set(KernelParameters parameters); // the user fixed at least one parameter
// The search axes on `device`: the parameters that exist there, with their allowed values.
std::vector<Axis> axes_on(Device device, KernelParameters parameters);
// Whether a call tunes: its own .autotune, or configure_tuning({.autotune = true}) for a call with no
// fixed parameters (fixed ones win over the global switch).
bool wants_tuning(bool call_autotune, KernelParameters parameters);

} // namespace mensurflow
