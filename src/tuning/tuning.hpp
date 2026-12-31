// The internal part of the tuning package: the search space, the search, and the tuning file. An op's
// controller describes its call as a Tunable and asks tuned_values() what to run with; nothing here knows
// about kernels or backends, because a point is measured by calling the op itself.
#pragma once

#include <mensurflow/device.hpp>
#include <mensurflow/tuning.hpp>

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace mensurflow {

// ---- The space ----

// One kernel parameter and the values it may take: one axis of the search space.
struct Axis {
    std::string name;
    std::vector<int> values;
};

// Kernel parameter values by name, e.g. {{"bm", 64}, {"bn", 64}}. Empty: every parameter at its default.
using KernelValues = std::vector<std::pair<std::string, int>>;

// The space is the Cartesian product of its axes; point i picks one value per axis (mixed radix).
int64_t space_size(const std::vector<Axis>& axes);
KernelValues space_point(const std::vector<Axis>& axes, int64_t index);
std::string values_text(const KernelValues& values); // "bm=64 bn=64", or "defaults"

// ---- The search ----

// Runs the op once with these values and waits for it to finish. Throws std::invalid_argument when the
// device rejects the values (e.g. a tile that needs more shared memory than it has): an invalid point.
using Runner = std::function<void(const KernelValues&)>;

struct TuneResult {
    KernelValues best; // empty if the defaults were fastest
    double best_ns = 0, default_ns = 0;
    int64_t measured = 0, invalid = 0;
};

// Searches the space with `run`, then times the winner again next to the defaults and keeps the faster.
// `label` names the search in progress lines.
TuneResult optimize(const std::vector<Axis>& axes, const Runner& run, const TuneOptions& options,
                    const std::string& label);

// ---- A call, as the tuner sees it ----

// A user parameter: part of the key. Sizes (m, n, k) match approximately, the rest exactly.
struct UserParam {
    std::string name;
    int64_t value;
    bool size;
};
using UserParams = std::vector<UserParam>;

struct Tunable {
    const char* op;  // the name in the file; matmul shares "gemm"
    UserParams user; // what the user's data looks like
    // The op's kernel parameters on a device, with their allowed values (none on MPS and cuBLAS).
    std::function<std::vector<Axis>(Device)> axes;
    // A Runner on `device`, with the call's inputs moved there once (by the tuner, never by the op).
    std::function<Runner(Device)> runner_on;
};

// The kernel values a call on `device` should use: the file's entry (exact, else the closest), else the
// defaults. With `tune` and no exact entry, it searches first and writes the result; with `all_devices`
// (the call's device was auto) it does that on every device and records the fastest one too. Inside a
// search it returns no values, so the points the tuner measures run exactly as given.
KernelValues tuned_values(const Tunable& call, Device device, bool tune, bool all_devices);

// Whether the program declared a tuning file and switched tuning on for every call: what an op checks
// before building its key, so a program without a file pays nothing for tuning.
struct TuningSwitches {
    bool file = false, autotune = false;
};
TuningSwitches tuning_switches();

// The fastest device the file recorded for this op and these user parameters (exact, else the closest);
// best_device() without an entry. With `leading`, an entry may have more user parameters than `user`
// (its op's options, such as an axis), and only the first ones are compared.
Device tuned_device(const std::string& op, const UserParams& user, bool leading = false);

} // namespace mensurflow
