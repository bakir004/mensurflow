// The layout of a strided view as the CUDA kernels read it. Included by the device code (NVRTC gets
// it as an in-memory header, see jit.cpp), by the host code that launches it, and by
// tests/ops/cuda_kernel_source_test.cpp, which runs the kernels on the CPU. So: no includes, and
// nothing but C++ that all three accept.
#pragma once

#ifdef __CUDACC__
#define MF_DEVICE __device__
#else
#define MF_DEVICE
#endif

// Threads per block of the elementwise kernels: one element per thread.
#define MF_BLOCK_THREADS 256

// Dimensions of size 1 are dropped before a view gets here, so every one has at least two elements
// and a view of this rank already has 2^40: no tensor that fits in memory needs more.
#define MF_MAX_DIMS 40

// Outermost dimension first; strides in elements, 0 for a broadcast dimension.
struct StridedDims {
    int rank;
    long long size[MF_MAX_DIMS];
    long long stride[MF_MAX_DIMS];
};

// Where element `index` (row-major) of the view is, in elements from its first one. The 64-bit
// divisions cost little: NVRTC guards each with a test and divides in 32 bits when both operands fit.
MF_DEVICE inline long long strided_offset(const StridedDims& dims, long long index) {
    long long offset = 0;
    for (int d = dims.rank - 1; d > 0; --d) {
        const long long next = index / dims.size[d];
        offset += (index - next * dims.size[d]) * dims.stride[d];
        index = next;
    }
    return offset + index * dims.stride[0];
}
