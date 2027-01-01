// dot: x·y. Its controller is src/ops/blas/dot.cpp; its kernels are src/backends/{cpu,cuda}/blas/dot.cpp and, on
// Metal and Vulkan, src/backends/kernels/dot.h.
//
// Like every op, it takes its tensors and then its "how" (kernel parameters, which decide only the speed).
// Every field left at 0 or unset is chosen by the library: the tuning file first, then the kernel's
// default. A value set by hand must be one of the allowed values (the error lists them), takes priority
// over the tuning file, and exists only on the devices its comment names; with the device on auto,
// setting it makes auto pick such a device.
#pragma once

#include <mensurflow/device.hpp>
#include <mensurflow/kernel.hpp>
#include <mensurflow/tensor.hpp>

namespace mensurflow {

// No user parameters besides the two vectors.
struct DotKernel {
    Device device = {};
    bool autotune = false; // search for the best parameters for this call and store them in the tuning file
    // CPU. The four CPU modes: threads = 1 (single-threaded) or more, each with simd off or on.
    int threads = 0;             // worker threads: 1 to the hardware threads; unset: more for more work
    Toggle simd = Toggle::unset; // vector instructions (NEON, SSE)
    // Our Metal and Vulkan kernel (src/backends/kernels/dot.h). (cuBLAS chooses its own.)
    int block = 0; // threads per workgroup: 1, 2, 4, ..., 64, 96, ..., 1024
    int items = 0; // elements each GPU thread adds before the partial sums are combined: 1, 2, 4, ..., 256
};

// x·y as a 0-d tensor. x and y are vectors of the same length.
Tensor dot(const Tensor& x, const Tensor& y, DotKernel how = {});

// The device the tuning file found fastest for a dot of n contiguous elements (kernel time, transfers not
// counted), from a call tuned on auto; best_device() without an entry. Ops never move data, so a program
// uses it to choose where to move its inputs: x = mf::to(x, mf::dot_device(n)).
Device dot_device(int64_t n);

} // namespace mensurflow
