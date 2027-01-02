// What every GPU kernel in this folder can use, in GLSL (Vulkan), MSL (Metal) and CUDA alike. A kernel file
// is written once in the subset the three share: C arithmetic and control flow, the types below, functions
// prefixed MF_FN, constructor-style casts (f32(x), never (float)x), and no pointers. Exactly one of MF_GLSL,
// MF_MSL, MF_CUDA is defined (src/backends/gpu.cpp and the CMake GLSL wrappers do it).
//
// A kernel file is included four times, MF_PART 1 to 4 (see map.h): 1 its params struct and helper
// functions, 2 its buffers (MF_IN, MF_OUT, MF_ATOMIC) and MF_PARAMS, 3 its shared memory (MF_SHARED), 4 its
// body. Its variant picks the element types: X_ID, Y_ID, O_ID, I_ID are dtype ids (0 f32, 1 i32, 2 i64,
// 3 bool), each 0 unless the variant sets it; X_T is the stored type of X_ID, XC the type it is computed in
// (bool is stored as one byte and computed as u32), and likewise Y_T, O_T, OC, I_T.
//
// Subgroups (CUDA's warps, Metal's SIMD-groups): MF_LANE is a thread's lane in its subgroup of MF_SG_SIZE
// threads, MF_SG_ID the subgroup's index in the workgroup, of MF_SUBGROUPS. mf_shuffle_down(v, d) is lane
// (MF_LANE + d)'s v and mf_broadcast0(v) lane 0's, for f32 and u32; every lane of the subgroup must call them
// together. The folds at the end of this file are built on them.

#define MF_CAT2(a, b) a##b
#define MF_CAT(a, b) MF_CAT2(a, b)

#ifndef X_ID
#define X_ID 0
#endif
#ifndef Y_ID
#define Y_ID 0
#endif
#ifndef O_ID
#define O_ID 0
#endif
#ifndef I_ID
#define I_ID 0
#endif

// ---- the language ----

#if defined(MF_GLSL)
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle_relative : require
#define u32 uint
#define i32 int
#define f32 float
#define i64 int64_t
#define u64 uint64_t
#define u8 uint8_t
#define MF_FN
#define LID gl_LocalInvocationID.x
#define BLOCK gl_WorkGroupSize.x
#define WG gl_WorkGroupID.x
#define GROUPS gl_NumWorkGroups.x
#define GID gl_GlobalInvocationID.x
#define NTHREADS (gl_NumWorkGroups.x * gl_WorkGroupSize.x)
#define MF_LANE gl_SubgroupInvocationID
#define MF_SG_ID gl_SubgroupID
#define MF_SG_SIZE gl_SubgroupSize
#define MF_SUBGROUPS gl_NumSubgroups
#define mf_shuffle_down(v, d) subgroupShuffleDown(v, d)
#define mf_broadcast0(v) subgroupBroadcastFirst(v)
#define BARRIER barrier()
#define INFINITY uintBitsToFloat(0x7f800000u)
#define NAN uintBitsToFloat(0x7fc00000u)
uint mf_mulhi(uint a, uint b) {
    uint high, low;
    umulExtended(a, b, high, low);
    return high;
}
#define mf_float_bits(x) floatBitsToUint(x)
#define mf_bits_float(x) uintBitsToFloat(x)
// GLSL's names for C's math functions.
#define fabs abs
#define rint roundEven
#define atan2 atan
#define fmax max
#define fmin min
float fmod(float x, float y) { return x - y * trunc(x / y); }
// Buffers: an atomic one is also declared as uint words at the same binding, for the atomics.
#define MF_IN(b, T, name) layout(std430, binding = b) readonly buffer MF_B##b { T name[]; };
#define MF_OUT(b, T, name) layout(std430, binding = b) buffer MF_B##b { T name[]; };
#define MF_ATOMIC(b, T, name) MF_OUT(b, T, name) layout(std430, binding = b) buffer MF_A##b { uint mf_bits_##name[]; };
#define MF_PARAMS(P) layout(push_constant) uniform MF_PC { P p; };
#define MF_SHARED(T, name, n) shared T name[n];
#define MF_CAS(buffer, i, expected, desired) atomicCompSwap(mf_bits_##buffer[i], expected, desired)
#define MF_HAS_I64 MF_INT64

#elif defined(MF_MSL)
#include <metal_stdlib>
using namespace metal;
typedef uint u32;
typedef int i32;
typedef float f32;
typedef long i64;
typedef ulong u64;
typedef uchar u8;
#define MF_FN inline
#define LID mf_lid
#define BLOCK mf_block
#define WG mf_wg
#define GROUPS mf_groups
#define GID mf_gid
#define NTHREADS mf_nthreads
#define MF_LANE mf_lane
#define MF_SG_ID mf_sg
#define MF_SG_SIZE mf_sg_size
#define MF_SUBGROUPS mf_subgroups
#define mf_shuffle_down(v, d) simd_shuffle_down(v, ushort(d))
#define mf_broadcast0(v) simd_broadcast_first(v)
#define mf_mulhi(a, b) mulhi(a, b)
#define BARRIER threadgroup_barrier(mem_flags::mem_threadgroup)
#define mf_float_bits(x) as_type<uint>(x)
#define mf_bits_float(x) as_type<float>(x)
#define MF_IN(b, T, name) device const T* name [[buffer(b)]],
#define MF_OUT(b, T, name) device T* name [[buffer(b)]],
#define MF_ATOMIC(b, T, name) device T* name [[buffer(b)]],
#define MF_PARAMS(P) constant P& p [[buffer(30)]],
#define MF_SHARED(T, name, n) threadgroup T name[n];
// Metal has only the weak compare-and-swap, which may fail without a change: retried until it succeeds or
// sees another value. Returns the value before, as GLSL's and CUDA's do.
inline uint mf_cas(device atomic_uint* word, uint expected, uint desired) {
    uint seen = expected;
    while (!atomic_compare_exchange_weak_explicit(word, &seen, desired, memory_order_relaxed, memory_order_relaxed)) {
        if (seen != expected) {
            return seen;
        }
    }
    return expected;
}
#define MF_CAS(buffer, i, expected, desired) mf_cas((device atomic_uint*)(buffer) + (i), expected, desired)
#define MF_HAS_I64 1

#elif defined(MF_CUDA)
typedef unsigned int u32;
typedef int i32;
typedef float f32;
typedef long long i64;
typedef unsigned long long u64;
typedef unsigned char u8;
#define MF_FN __device__ inline
#define LID threadIdx.x
#define BLOCK blockDim.x
#define WG blockIdx.x
#define GROUPS gridDim.x
#define GID (blockIdx.x * blockDim.x + threadIdx.x)
#define NTHREADS (gridDim.x * blockDim.x)
#define MF_LANE (threadIdx.x & 31u)
#define MF_SG_ID (threadIdx.x >> 5)
#define MF_SG_SIZE 32u
#define MF_SUBGROUPS ((blockDim.x + 31u) >> 5)
// The lanes of this thread's warp that exist: all 32, except in a last warp cut short by the block size.
__device__ inline unsigned mf_warp_mask() {
    const unsigned width = min(32u, blockDim.x - (threadIdx.x & ~31u));
    return width == 32u ? 0xffffffffu : ((1u << width) - 1u);
}
#define mf_shuffle_down(v, d) __shfl_down_sync(mf_warp_mask(), v, d)
#define mf_broadcast0(v) __shfl_sync(mf_warp_mask(), v, 0)
#define mf_mulhi(a, b) __umulhi(a, b)
#define BARRIER __syncthreads()
#define INFINITY __int_as_float(0x7f800000)
#define NAN __int_as_float(0x7fc00000)
#define mf_float_bits(x) __float_as_uint(x)
#define mf_bits_float(x) __uint_as_float(x)
#define MF_IN(b, T, name) const T* __restrict__ name,
#define MF_OUT(b, T, name) T* name,
#define MF_ATOMIC(b, T, name) T* name,
#define MF_PARAMS(P) P p,
#define MF_SHARED(T, name, n) __shared__ T name[n];
#define MF_CAS(buffer, i, expected, desired) atomicCAS((unsigned int*)(buffer) + (i), expected, desired)
#define MF_HAS_I64 1
#endif

// ---- dtypes ----

#define MF_STORED_0 f32
#define MF_STORED_1 i32
#define MF_STORED_2 i64
#define MF_STORED_3 u8
#define MF_COMPUTED_0 f32
#define MF_COMPUTED_1 i32
#define MF_COMPUTED_2 i64
#define MF_COMPUTED_3 u32
#define X_T MF_CAT(MF_STORED_, X_ID)
#define XC MF_CAT(MF_COMPUTED_, X_ID)
#define Y_T MF_CAT(MF_STORED_, Y_ID)
#define YC MF_CAT(MF_COMPUTED_, Y_ID)
#define O_T MF_CAT(MF_STORED_, O_ID)
#define OC MF_CAT(MF_COMPUTED_, O_ID)
#define I_T MF_CAT(MF_STORED_, I_ID)

// An index of I_T as i64, or as i32 where the variant has no 64-bit integers.
#if MF_HAS_I64
#define MF_INDEX i64
#else
#define MF_INDEX i32
#endif

// Element `rest` of a shape of `rank` dimensions (row-major) as an offset: base + sum of index[d] * strides[d].
// Strides are 32-bit two's complement, which unsigned arithmetic adds correctly.
#define MF_OFFSET(result, base, rest_in, rank, shape, strides)          \
    {                                                                   \
        u32 mf_rest = rest_in;                                          \
        result = base;                                                  \
        for (int mf_d = int(rank) - 1; mf_d >= 0; --mf_d) {             \
            result += (mf_rest % shape[mf_d]) * strides[mf_d];          \
            mf_rest /= shape[mf_d];                                     \
        }                                                               \
    }

// n / d for every 32-bit n and a divisor d of at least 2, by a multiply-high and shifts instead of the
// GPU's slow integer division: magic and shift from the host's magic_divider (src/tensor/layout.cpp).
MF_FN u32 mf_divide(u32 n, u32 magic, u32 shift) {
    const u32 t = mf_mulhi(n, magic);
    return (t + ((n - t) >> 1u)) >> (shift - 1u);
}

// ---- the mf_* functions of the elementwise table (src/ops/elementwise/table.def) ----
// Those every GPU's library lacks or defines differently from the CPU (src/backends/cpu/elementwise/prelude.hpp):
// log1p, expm1, erf, pow of a negative base, NaN-propagating maximum, integer division by 0.

MF_FN float mf_abs(float x) { return fabs(x); }
MF_FN float mf_sqrt(float x) { return sqrt(x); }
MF_FN float mf_exp(float x) { return exp(x); }
MF_FN float mf_log(float x) { return log(x); }
MF_FN float mf_log2(float x) { return log2(x); }
MF_FN float mf_log10(float x) { return log2(x) * 0.30102999566398120f; }
// log(1 + x) and exp(x) - 1 without losing the digits of a small x (W. Kahan's forms).
MF_FN float mf_log1p(float x) {
    const float u = 1.0f + x;
    return u == 1.0f ? x : (isinf(u) ? u : log(u) * x / (u - 1.0f));
}
MF_FN float mf_expm1(float x) {
    if (fabs(x) < 1e-5f) {
        return x + 0.5f * x * x;
    }
    const float u = exp(x);
    return u == 1.0f ? x : (u - 1.0f == -1.0f ? -1.0f : (isinf(u) ? u : (u - 1.0f) * x / log(u)));
}
MF_FN float mf_sin(float x) { return sin(x); }
MF_FN float mf_cos(float x) { return cos(x); }
MF_FN float mf_tan(float x) { return tan(x); }
MF_FN float mf_asin(float x) { return asin(x); }
MF_FN float mf_acos(float x) { return acos(x); }
MF_FN float mf_atan(float x) { return atan(x); }
MF_FN float mf_sinh(float x) { return sinh(x); }
MF_FN float mf_cosh(float x) { return cosh(x); }
MF_FN float mf_tanh(float x) { return fabs(x) > 15.0f ? (x > 0.0f ? 1.0f : -1.0f) : tanh(x); } // tanh(large) is NaN on some GPUs
MF_FN float mf_asinh(float x) { return asinh(x); }
MF_FN float mf_acosh(float x) { return acosh(x); }
MF_FN float mf_atanh(float x) { return atanh(x); }
// erf: its Taylor series near 0, else Abramowitz and Stegun 7.1.26 (error below 1.5e-7).
MF_FN float mf_erf(float x) {
    const float ax = fabs(x);
    if (ax < 0.5f) {
        const float x2 = x * x;
        return x * (1.1283791670955126f + x2 * (-0.37612638903183754f + x2 * (0.11283791670955126f +
                    x2 * (-0.026866170645131252f + x2 * 0.005223977625442188f))));
    }
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t +
                            0.254829592f) * t * exp(-ax * ax);
    return x < 0.0f ? -y : y;
}
MF_FN float mf_floor(float x) { return floor(x); }
MF_FN float mf_ceil(float x) { return ceil(x); }
MF_FN float mf_trunc(float x) { return trunc(x); }
MF_FN float mf_rint(float x) { return rint(x); }
MF_FN float mf_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + exp(-x));
    }
    const float z = exp(x);
    return z / (1.0f + z);
}
// The GPUs' pow is undefined or NaN for x < 0 and for x = 0 with y <= 0: those follow C's pow here.
MF_FN float mf_pow(float x, float y) {
    if (y == 0.0f) {
        return 1.0f;
    }
    if (x == 0.0f) {
        return y < 0.0f ? INFINITY : 0.0f;
    }
    if (x < 0.0f) {
        if (y != floor(y)) {
            return NAN;
        }
        const float r = pow(-x, y);
        return fmod(y, 2.0f) != 0.0f ? -r : r;
    }
    return pow(x, y);
}
MF_FN float mf_atan2(float y, float x) { return (x == 0.0f && y == 0.0f) ? 0.0f : atan2(y, x); }
MF_FN bool mf_isnan(float x) { return isnan(x); }
MF_FN bool mf_isinf(float x) { return isinf(x); }
MF_FN float mf_finite_or_zero(float x) { return (isinf(x) || isnan(x)) ? 0.0f : x; }
MF_FN float mf_div(float x, float y) { return x / y; }
MF_FN float mf_maximum(float x, float y) { return (isnan(x) || isnan(y)) ? x + y : fmax(x, y); }
MF_FN float mf_minimum(float x, float y) { return (isnan(x) || isnan(y)) ? x + y : fmin(x, y); }
MF_FN float mf_fmod(float x, float y) { return fmod(x, y); }
MF_FN float mf_remainder(float x, float y) {
    const float r = fmod(x, y);
    return (r != 0.0f && ((r < 0.0f) != (y < 0.0f))) ? r + y : r;
}
MF_FN float mf_floor_div(float x, float y) { return floor(x / y); }
// The slopes of gelu and silu at x, for their backward passes (table.def's gelu_grad, silu_grad). gelu's
// exact slope is Φ(x) + x φ(x); with approximate != 0, that of its tanh form. Both tend to 1 and 0 at ±∞.
MF_FN float mf_gelu_slope(float x, float approximate) {
    if (approximate != 0.0f) {
        const float c = 0.7978845608028654f, t = mf_tanh(c * (x + 0.044715f * x * x * x));
        return 0.5f * (1.0f + t) + 0.5f * c * x * (1.0f - t * t) * (1.0f + 3.0f * 0.044715f * x * x);
    }
    return 0.5f * (1.0f + mf_erf(x * 0.7071067811865476f)) + x * 0.3989422804014327f * exp(-0.5f * x * x);
}
MF_FN float mf_silu_slope(float x) {
    const float s = mf_sigmoid(x);
    return s * (1.0f + x * (1.0f - s));
}

// Integers: as the CPU's (C semantics written out, since GLSL leaves % of negatives undefined): division
// truncates and by 0 gives 0, the remainder has the dividend's sign, shifts outside [0, width) give 0 to
// the left and the sign to the right. Every division goes through mf_divisor, which is never 0 or -1:
// selecting after dividing would still divide by 0 where a vectorizer computes both sides (and crashed
// MSVC's optimizer outright).
#define MF_INTEGER_FUNCTIONS(T, WIDTH)                                                                     \
    MF_FN T mf_abs(T x) { return x < T(0) ? T(-x) : x; }                                                  \
    MF_FN T mf_divisor(T y) { return (y == T(0) || y == T(-1)) ? T(1) : y; }                              \
    MF_FN T mf_div(T x, T y) { return y == T(0) ? T(0) : (y == T(-1) ? T(-x) : T(x / mf_divisor(y))); }   \
    MF_FN T mf_maximum(T x, T y) { return x > y ? x : y; }                                                \
    MF_FN T mf_minimum(T x, T y) { return x < y ? x : y; }                                                \
    MF_FN T mf_fmod(T x, T y) { return (y == T(0) || y == T(-1)) ? T(0) : T(x - (x / mf_divisor(y)) * y); } \
    MF_FN T mf_remainder(T x, T y) {                                                                      \
        const T r = mf_fmod(x, y);                                                                        \
        return (r != T(0) && ((r < T(0)) != (y < T(0)))) ? T(r + y) : r;                                  \
    }                                                                                                     \
    MF_FN T mf_floor_div(T x, T y) {                                                                      \
        const T q = mf_div(x, y);                                                                         \
        return (y != T(0) && mf_fmod(x, y) != T(0) && ((x < T(0)) != (y < T(0)))) ? T(q - T(1)) : q;     \
    }                                                                                                     \
    MF_FN T mf_shift_left(T x, T count) { return (count < T(0) || count >= T(WIDTH)) ? T(0) : T(x << count); } \
    MF_FN T mf_shift_right(T x, T count) {                                                                \
        return (count < T(0) || count >= T(WIDTH)) ? (x < T(0) ? T(-1) : T(0)) : T(x >> count);          \
    }
MF_INTEGER_FUNCTIONS(i32, 32)
#if MF_HAS_I64
MF_INTEGER_FUNCTIONS(i64, 64)
#endif
// bool as computed (u32 0 or 1): only the table's comparisons and copies take it.
MF_FN u32 mf_abs(u32 x) { return x; }

// ---- folds across threads ----

// The lanes of this thread's subgroup that exist: MF_SG_SIZE, except in a last subgroup cut short by BLOCK.
#define MF_SG_WIDTH min(MF_SG_SIZE, BLOCK - MF_SG_ID * MF_SG_SIZE)

// v (a variable) folded with combine over the first `width` lanes of the subgroup, into lane 0's v: log2 of
// the subgroup's size shuffles, no shared memory and no barrier. Every lane of the subgroup takes part.
#define MF_SUBGROUP_FOLD(T, v, combine, width)                      \
    {                                                               \
        for (u32 mf_o = 1u; mf_o < MF_SG_SIZE; mf_o *= 2u) {        \
            const T mf_t = mf_shuffle_down(v, mf_o);                \
            if (MF_LANE + mf_o < (width)) {                         \
                v = combine(v, mf_t);                               \
            }                                                       \
        }                                                           \
    }

// The same, with the result in every lane's v.
#define MF_SUBGROUP_ALL(T, v, combine)                              \
    {                                                               \
        MF_SUBGROUP_FOLD(T, v, combine, MF_SG_WIDTH)                \
        v = mf_broadcast0(v);                                       \
    }

// `value` folded with combine over the whole workgroup into every thread's `result`: each subgroup folds
// its lanes by shuffles, subgroup 0 folds the subgroups' results (one slot each in `scratch`, a shared array
// of at least BLOCK / 8 entries), and the result comes back through scratch[0]. Three barriers, where a
// tree in shared memory takes one per halving. Every thread of the workgroup takes part.
#define MF_WORKGROUP_FOLD(T, result, value, combine, scratch)                          \
    {                                                                                  \
        T mf_v = value;                                                                \
        MF_SUBGROUP_FOLD(T, mf_v, combine, MF_SG_WIDTH)                                \
        if (MF_LANE == 0u) {                                                           \
            scratch[MF_SG_ID] = mf_v;                                                  \
        }                                                                              \
        BARRIER;                                                                       \
        if (MF_SG_ID == 0u) {                                                          \
            const u32 mf_count = MF_SUBGROUPS;                                         \
            T mf_w = scratch[MF_LANE < mf_count ? MF_LANE : 0u];                       \
            for (u32 mf_i = MF_LANE + MF_SG_SIZE; mf_i < mf_count; mf_i += MF_SG_SIZE) { \
                mf_w = combine(mf_w, scratch[mf_i]);                                   \
            }                                                                          \
            MF_SUBGROUP_FOLD(T, mf_w, combine, min(MF_SG_SIZE, mf_count))              \
            if (MF_LANE == 0u) {                                                       \
                scratch[0] = mf_w;                                                     \
            }                                                                          \
        }                                                                              \
        BARRIER;                                                                       \
        result = scratch[0];                                                           \
        BARRIER;                                                                       \
    }

#define MF_ADD(a, b) ((a) + (b))
#define MF_MAX(a, b) mf_maximum(a, b)
