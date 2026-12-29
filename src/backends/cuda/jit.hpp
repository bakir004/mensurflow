// Our own CUDA kernels, for what cuBLAS cannot do. Their source (kernels/*.cu) is embedded in the
// library, compiled by NVRTC on first use in the process and loaded through the CUDA runtime, so
// the build needs neither nvcc nor a host compiler it supports.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <string>

namespace mensurflow::detail::cuda {

// PTX of the combined CUDA sources for one architecture, e.g. "compute_86". Needs no GPU. Throws
// runtime_error with NVRTC's log when it does not compile.
std::string compile_elementwise(const std::string& architecture);

// The named kernel of the combined CUDA sources for the calling thread's current device. The first
// call for an architecture compiles (a fraction of a second); later ones look it up. Thread-safe.
cudaKernel_t elementwise_kernel(const std::string& name);

// Launch a fixed number of full blocks for cooperative reductions.
void launch_blocks(const char* name, int blocks, void** args, cudaStream_t stream);

// Queues that kernel with one thread per output element, n > 0 in all, in blocks of
// MF_BLOCK_THREADS. `args` points to the kernel's arguments, which are copied before it returns.
void launch_elementwise(const char* name, std::int64_t n, void** args, cudaStream_t stream);

} // namespace mensurflow::detail::cuda
