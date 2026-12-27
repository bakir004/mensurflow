// Elementwise kernels cuBLAS cannot express, and the copy that packs a strided view. Compiled at run time by NVRTC (jit.cpp), so the build
// needs no nvcc. One thread per output element; the output is contiguous.
#include "strided.h"

// The CPU's rule (relu_f32): negative values become +0. A NaN is not less than 0 and -0 is not
// either, so both pass through with their bits unchanged. fmaxf(v, 0) would turn NaN into 0.
__device__ inline float relu(float v) { return v < 0.0f ? 0.0f : v; }

extern "C" __global__ void relu_contiguous(const float* x, float* y, long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * MF_BLOCK_THREADS + threadIdx.x;
    if (i < n) {
        y[i] = relu(x[i]);
    }
}

extern "C" __global__ void relu_strided(const float* x, float* y, long long n,
                                        const StridedDims dims) {
    const long long i = static_cast<long long>(blockIdx.x) * MF_BLOCK_THREADS + threadIdx.x;
    if (i < n) {
        y[i] = relu(x[strided_offset(dims, i)]);
    }
}

// Any 4-byte elements: moved as integers, so every bit pattern survives.
extern "C" __global__ void copy_strided(const unsigned int* x, unsigned int* y, long long n,
                                        const StridedDims dims) {
    const long long i = static_cast<long long>(blockIdx.x) * MF_BLOCK_THREADS + threadIdx.x;
    if (i < n) {
        y[i] = x[strided_offset(dims, i)];
    }
}
