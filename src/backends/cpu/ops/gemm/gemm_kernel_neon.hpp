// The NEON micro-kernel of the packed GEMM (gemm_packed.cpp) for 64-bit ARM (Apple M-series, AWS
// Graviton, Ampere): an 8 x 12 tile of C, BLIS's ARMv8 single-precision shape.
//
// NOT MEASURED. It is checked for correctness (the macOS CI job runs gemm_packed_test on Apple
// silicon) but not timed on any machine yet. The design carries over what was measured on the
// Ryzen 9 5900X with the 6 x 16 AVX2 kernel:
//   - registers: 32 vector registers of 4 floats, so 8 rows x 3 vectors = 24 accumulators, 3 vectors
//     of B and 2 of A; each A value is used straight from its lane (FMLA by element), so there is
//     no broadcast at all;
//   - the block sizes stay the 5900X's (MC = 240, KC = 768, set in initial_blocking): an A panel is
//     8 x 768 floats = 24 KB and a B panel 768 x 12 floats = 36 KB, both well inside the 64-128 KB
//     level-1 caches of these cores.
// On 64-bit ARM NEON is always present, so this kernel is chosen at compile time.
//
// Packed layouts (as for every kernel): A panel, for each depth step p, 8 floats A[i0..i0+7][p];
// B panel, for each p, 12 floats B[p][j0..j0+11].
#pragma once

#include <cstdint>

#ifndef MENSURFLOW_KERNEL_EMULATION // the kernel tests include an emulation of the intrinsics
#include <arm_neon.h>
#endif

namespace mensurflow::cpu::detail {

constexpr std::int64_t neon_mr = 8;
constexpr std::int64_t neon_nr = 12;

// C[8,12] (row stride ldc) = or += sum over p < kc of pa[p*8 + r] * pb[p*12 + j].
inline void kernel_8x12_neon(std::int64_t kc, const float* pa, const float* pb, float* c,
                             std::int64_t ldc, bool accumulate) {
#define MENSURFLOW_ROW_NEON(r)                                                                     \
    float32x4_t c##r##0 = vdupq_n_f32(0.0f), c##r##1 = vdupq_n_f32(0.0f),                          \
                c##r##2 = vdupq_n_f32(0.0f);
    MENSURFLOW_ROW_NEON(0)
    MENSURFLOW_ROW_NEON(1)
    MENSURFLOW_ROW_NEON(2)
    MENSURFLOW_ROW_NEON(3)
    MENSURFLOW_ROW_NEON(4)
    MENSURFLOW_ROW_NEON(5)
    MENSURFLOW_ROW_NEON(6)
    MENSURFLOW_ROW_NEON(7)
#undef MENSURFLOW_ROW_NEON

    for (std::int64_t p = 0; p < kc; ++p) {
        const float32x4_t b0 = vld1q_f32(pb);
        const float32x4_t b1 = vld1q_f32(pb + 4);
        const float32x4_t b2 = vld1q_f32(pb + 8);
        const float32x4_t a0 = vld1q_f32(pa);     // rows 0-3
        const float32x4_t a1 = vld1q_f32(pa + 4); // rows 4-7
#define MENSURFLOW_FMA_NEON(r, a, lane)                                                            \
    c##r##0 = vfmaq_laneq_f32(c##r##0, b0, a, lane);                                               \
    c##r##1 = vfmaq_laneq_f32(c##r##1, b1, a, lane);                                               \
    c##r##2 = vfmaq_laneq_f32(c##r##2, b2, a, lane);
        MENSURFLOW_FMA_NEON(0, a0, 0)
        MENSURFLOW_FMA_NEON(1, a0, 1)
        MENSURFLOW_FMA_NEON(2, a0, 2)
        MENSURFLOW_FMA_NEON(3, a0, 3)
        MENSURFLOW_FMA_NEON(4, a1, 0)
        MENSURFLOW_FMA_NEON(5, a1, 1)
        MENSURFLOW_FMA_NEON(6, a1, 2)
        MENSURFLOW_FMA_NEON(7, a1, 3)
#undef MENSURFLOW_FMA_NEON
        pa += 8;
        pb += 12;
    }

#define MENSURFLOW_STORE_NEON(r)                                                                   \
    {                                                                                              \
        float* row = c + (r) * ldc;                                                                \
        if (accumulate) {                                                                          \
            c##r##0 = vaddq_f32(c##r##0, vld1q_f32(row));                                          \
            c##r##1 = vaddq_f32(c##r##1, vld1q_f32(row + 4));                                      \
            c##r##2 = vaddq_f32(c##r##2, vld1q_f32(row + 8));                                      \
        }                                                                                          \
        vst1q_f32(row, c##r##0);                                                                   \
        vst1q_f32(row + 4, c##r##1);                                                               \
        vst1q_f32(row + 8, c##r##2);                                                               \
    }
    MENSURFLOW_STORE_NEON(0)
    MENSURFLOW_STORE_NEON(1)
    MENSURFLOW_STORE_NEON(2)
    MENSURFLOW_STORE_NEON(3)
    MENSURFLOW_STORE_NEON(4)
    MENSURFLOW_STORE_NEON(5)
    MENSURFLOW_STORE_NEON(6)
    MENSURFLOW_STORE_NEON(7)
#undef MENSURFLOW_STORE_NEON
}

} // namespace mensurflow::cpu::detail
