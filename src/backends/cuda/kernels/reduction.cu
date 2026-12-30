// Compiled alongside elementwise.cu. Inactive lanes contribute the operation's identity.
// Only thread zero uses the final block result.
#include "strided.h"

struct Sum {
    double identity = 0.0;

    __device__ double combine(double a, double b) const { return a + b; }
};

struct Extremum {
    float identity; // -infinity for max, +infinity for min

    __device__ float combine(float a, float b) const {
        // Ordinary min/max intrinsics can discard a NaN when the other operand is finite.
        if (a != a)
            return a;
        if (b != b)
            return b;
        const bool maximum = identity < 0;
        if (a == 0.0f && b == 0.0f) {
            // CPU max explicitly returns +0 for every zero tie, including two -0s.
            return maximum ? 0.0f : (signbit(a) ? a : b);
        }
        return maximum ? (a > b ? a : b) : (a < b ? a : b);
    }
};

template <typename T, typename Op> __device__ inline T warp_reduce(T value, Op op) {
    for (int offset = 16; offset; offset /= 2) {
        value = op.combine(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    return value;
}

template <typename T, typename Op> __device__ inline T block_reduce(T value, Op op) {
    static_assert(MF_BLOCK_THREADS % 32 == 0);
    __shared__ T partial[MF_BLOCK_THREADS / 32];
    const unsigned int tid = threadIdx.x;
    value = warp_reduce(value, op);
    if (tid % 32 == 0) {
        partial[tid / 32] = value;
    }
    __syncthreads();
    if (tid < 32) {
        return warp_reduce(tid < MF_BLOCK_THREADS / 32 ? partial[tid] : op.identity, op);
    }
    return op.identity;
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
    value = block_reduce(value, Sum{});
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
    value = block_reduce(value, Sum{});
    if (threadIdx.x == 0) {
        *out = static_cast<float>(value / divisor);
    }
}

// The second pass reads the contiguous block results with a single block.
extern "C" __global__ void extrema_f32(const float* x, long long n, const StridedDims dims,
                                       float* partials, float* out, float identity) {
    const Extremum op{identity};
    float value = identity;
    const long long step = static_cast<long long>(gridDim.x) * MF_BLOCK_THREADS;
    for (long long i = static_cast<long long>(blockIdx.x) * MF_BLOCK_THREADS + threadIdx.x; i < n;
         i += step) {
        value = op.combine(value, x[dims.rank ? strided_offset(dims, i) : i]);
    }
    value = block_reduce(value, op);
    if (threadIdx.x == 0) {
        if (partials)
            partials[blockIdx.x] = value;
        else
            *out = value;
    }
}

extern "C" __global__ void finish_extrema_f32(const float* partials, int count, float* out,
                                              float identity) {
    const Extremum op{identity};
    float value = identity;
    for (int i = threadIdx.x; i < count; i += MF_BLOCK_THREADS) {
        value = op.combine(value, partials[i]);
    }
    value = block_reduce(value, op);
    if (threadIdx.x == 0)
        *out = value;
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
        value = block_reduce(value, Sum{});
        if (threadIdx.x == 0) {
            out[line] = static_cast<float>(value / divisor);
        }
        // Finish reading shared warp sums before the block reuses them for another line.
        if (line + gridDim.x < lines) {
            __syncthreads();
        }
    }
}
