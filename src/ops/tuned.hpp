// The kernel parameters of every op whose "how" is a Kernel (include/mensurflow/kernel.hpp), handled the way
// dot and gemm handle theirs: checked against their lists, read from the tuning file, searched for when the
// call tunes. A controller opens a TunedScope first and runs with its `how`:
//
//     Tensor softmax(const Tensor& x, int axis, Kernel how) {
//         const TunedScope tuned("softmax", gpu_use, how, {x}, {{"axis", axis, false}},
//                                [=](const std::vector<Tensor>& in, const Kernel& k) { softmax(in[0], axis, k); });
//         how = tuned.how;
//         ...
//
// The tuning file keys the op by name and by its inputs' shapes: "a0=4096 a1=4096" for a [4096, 4096] first
// input, b0, b1, ... for the second, then the op's options. A point of the search is measured by calling
// the op again through `rerun`, on copies of the inputs the tuner moved to the device.
//
// While a scope is open, the ops called inside it (softmax's max, sub, exp, sum, div) take its parameters as
// they are: the outermost op checked them and chose them for the whole call, and is the one that is tuned.
// An inner op ignores the parameters its kernels do not read.
#pragma once

#include <mensurflow/kernel.hpp>
#include <mensurflow/tensor.hpp>

#include "tuning/tuning.hpp"

#include <functional>
#include <vector>

namespace mensurflow {

// Which of Kernel's parameters an op's kernels read.
struct KernelUse {
    bool threads = true; // CPU worker threads
    bool simd = true;    // CPU vector instructions
    bool gpu = true;     // block and items: the op runs on our GPU map and reduce kernels
};
inline constexpr KernelUse gpu_use = {};                     // CPU and GPU, both CPU modes
inline constexpr KernelUse threads_use = {true, false, true}; // CPU (threads only) and GPU
inline constexpr KernelUse cpu_use = {true, false, false};    // a CPU kernel run on threads
inline constexpr KernelUse cpu_simd_use = {true, true, false};
inline constexpr KernelUse no_use = {false, false, false}; // a CPU kernel on one thread: nothing to choose
inline constexpr KernelUse block_use = {false, false, true}; // a CPU kernel on one thread, and our GPU kernels

// Runs the op once with fixed parameters on inputs already on k.device. Its result is discarded.
using Rerun = std::function<void(const std::vector<Tensor>& inputs, const Kernel& k)>;

struct TunedScope {
    Kernel how; // what the op runs with: the device chosen, the parameters set (or left to the defaults)

    // `inputs` are the op's tensor arguments in order (an absent optional one as Tensor{}); `options` are
    // its other arguments that change the work (an axis, a kernel size), exact parts of the key.
    TunedScope(const char* op, KernelUse use, const Kernel& requested, std::vector<Tensor> inputs,
               UserParams options, const Rerun& rerun);
    ~TunedScope();
    TunedScope(const TunedScope&) = delete;
    TunedScope& operator=(const TunedScope&) = delete;
};

// An optional tensor argument in a scope's inputs (Tensor{} when absent), and back in its rerun.
inline Tensor optional_input(const Tensor* t) { return t ? *t : Tensor{}; }
inline const Tensor* optional_arg(const Tensor& t) { return t.storage ? &t : nullptr; }

// The key's shape part, as above: a0, a1, ... for the first input, b0, ... for the second; a tensor that is
// not f32 adds its dtype (at, bt, ...).
UserParams shape_params(const std::vector<Tensor>& inputs);

} // namespace mensurflow
