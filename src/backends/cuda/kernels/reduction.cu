// Compiled alongside elementwise.cu. Every lane participates, including the zero-filled
// tail of a block. Only thread zero uses the final block sum.
#include "strided.h"

__device__ inline double warp_sum(double value) {
    for (int offset = 16; offset; offset /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ inline double block_sum(double value) {
    static_assert(MF_BLOCK_THREADS % 32 == 0);
    __shared__ double partial[MF_BLOCK_THREADS / 32];
    const unsigned int tid = threadIdx.x;
    value = warp_sum(value);
    if (tid % 32 == 0) {
        partial[tid / 32] = value;
    }
    __syncthreads();
    if (tid < 32) {
        return warp_sum(tid < MF_BLOCK_THREADS / 32 ? partial[tid] : 0.0);
    }
    return 0.0;
}

// A rank of zero denotes contiguous data. For a single block, write the result directly.
// Otherwise keep partials in double until the final division, as in the CPU mean.
extern "C" __global__ void reduce_f32(const float* x, long long n, const StridedDims dims,
                                      double* partials, float* out, long long divisor) {
    double value = 0.0;
    const long long step = static_cast<long long>(gridDim.x) * MF_BLOCK_THREADS;
    for (long long i = static_cast<long long>(blockIdx.x) * MF_BLOCK_THREADS + threadIdx.x; i < n;
         i += step) {
        value += x[dims.rank ? strided_offset(dims, i) : i];
    }
    value = block_sum(value);
    if (threadIdx.x == 0) {
        if (partials) {
            partials[blockIdx.x] = value;
        } else {
            *out = static_cast<float>(value / divisor);
        }
    }
}

extern "C" __global__ void finish_reduce_f32(const double* partials, int count, float* out,
                                             long long divisor) {
    double value = 0.0;
    for (int i = threadIdx.x; i < count; i += MF_BLOCK_THREADS) {
        value += partials[i];
    }
    value = block_sum(value);
    if (threadIdx.x == 0) {
        *out = static_cast<float>(value / divisor);
    }
}

// One block reduces one input line at a time. The remaining axes map an output
// index to its line's first element. A zero stride repeats the same input value.
extern "C" __global__ void reduce_axis_f32(const float* x, float* out, const StridedDims dims,
                                           long long lines, long long width, long long stride,
                                           long long divisor) {
    for (long long line = blockIdx.x; line < lines; line += gridDim.x) {
        const long long base = strided_offset(dims, line);
        double value = 0.0;
        for (long long k = threadIdx.x; k < width; k += MF_BLOCK_THREADS) {
            value += x[base + k * stride];
        }
        value = block_sum(value);
        if (threadIdx.x == 0) {
            out[line] = static_cast<float>(value / divisor);
        }
        // Finish reading shared warp sums before the block reuses them for another line.
        if (line + gridDim.x < lines) {
            __syncthreads();
        }
    }
}
