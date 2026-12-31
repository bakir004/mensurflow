// Shared by every op's "how" struct (its kernel parameters).
#pragma once

#include <mensurflow/device.hpp>

namespace mensurflow {

// A kernel option that can be forced on or off; unset lets the library choose.
enum class Toggle {
    unset,
    off,
    on,
};

// The "how" of every op outside BLAS: where it runs and its kernel parameters, like DotKernel and GemmKernel.
// Every field left unset (0) is chosen by the library: from the tuning file if the program declared one,
// else the kernel's defaults. A value outside a parameter's list, or a parameter the op's kernel does not
// have on the call's device, throws and names the allowed values. Each op's header says which it reads.
//
// Every such op is tuned under its own name ("relu", "softmax", "conv2d") and its input shapes, exactly
// like dot and gemm: .autotune = true (or --autotune) searches for the best parameters on the call's device,
// or on every device for a call on auto, and writes them to the tuning file; best_device_for() (tuning.hpp)
// then says which device was fastest. An op built from other ops is tuned as a whole, and the ops inside it
// run with its parameters.
struct Kernel {
    Device device = {};    // auto: where the inputs are
    bool autotune = false; // search for the best parameters for this call and store them in the tuning file
    // CPU.
    int threads = 0;             // worker threads: 1 to the hardware threads; unset: more for more work
    Toggle simd = Toggle::unset; // vector instructions; unset: on where the kernel has them
    // Our GPU kernels (Metal, Vulkan, CUDA): the elementwise map and the reduction every op is built from.
    int block = 0; // threads per workgroup: 32, 64, 128, 256, 512 or 1024 (the device may allow fewer)
    int items = 0; // elements each thread handles: 1, 2, 4, ..., 64. Map: consecutive strides of the grid;
                   // reduction: the least a thread adds up before the workgroup combines (splits long runs)
};

} // namespace mensurflow
