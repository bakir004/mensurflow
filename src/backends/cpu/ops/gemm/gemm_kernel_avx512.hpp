// The AVX-512 micro-kernel of the packed GEMM (gemm_packed.cpp): a 12 x 32 tile of C.
//
// NOT MEASURED. No machine of the team has AVX-512 (the Ryzen 9 5900X and 5500 are Zen 3, the
// laptops are Skylake / Comet Lake / Zen 3+). The design carries over what was measured on the 5900X
// with the 6 x 16 AVX2 kernel:
//   - registers: 32 vector registers, so 12 rows x 2 vectors = 24 accumulators, 2 vectors of B and a
//     broadcast of A (the 6 x 16 kernel uses 12 + 2 + 1 of 16 the same way);
//   - depth block KC = 384 and row block MC = 480 (set in initial_blocking): an A panel is then
//     12 x 384 floats = 18 KB and a B panel 384 x 32 floats = 48 KB, the same sizes as the 6 x 16
//     panels with KC = 768 that were fastest on the 5900X, and an A block (MC x KC) of 720 KB as there;
//   - the C tile is prefetched with write intent before the depth loop (prefetch 5, the 5900X
//     default, section 21 of docs/MATMUL_OPTIMIZATION.md).
// It is chosen at run time (CPUID), so a CPU without AVX-512 never runs it.
//
// Packed layouts (as for every kernel): A panel, for each depth step p, 12 floats A[i0..i0+11][p];
// B panel, for each p, 32 floats B[p][j0..j0+31].
#pragma once

#include <cstdint>

#ifndef MENSURFLOW_KERNEL_EMULATION // the kernel tests include an emulation of the intrinsics
#include <immintrin.h>
#endif

#ifndef MENSURFLOW_TARGET_AVX512
#if defined(_MSC_VER) && !defined(__clang__)
#define MENSURFLOW_TARGET_AVX512
#else
#define MENSURFLOW_TARGET_AVX512 __attribute__((target("avx512f,avx2,fma")))
#endif
#endif

#ifndef MENSURFLOW_PREFETCH_WRITE
#if defined(_MSC_VER) && !defined(__clang__)
#define MENSURFLOW_PREFETCH_WRITE(p) _m_prefetchw(p)
#else
#define MENSURFLOW_PREFETCH_WRITE(p) __builtin_prefetch((p), 1, 3)
#endif
#endif

namespace mensurflow::cpu::detail {

constexpr std::int64_t avx512_mr = 12;
constexpr std::int64_t avx512_nr = 32;

// C[12,32] (row stride ldc) = or += sum over p < kc of pa[p*12 + r] * pb[p*32 + j].
MENSURFLOW_TARGET_AVX512 inline void kernel_12x32_avx512(std::int64_t kc, const float* pa,
                                                         const float* pb, float* c,
                                                         std::int64_t ldc, bool accumulate) {
    for (int r = 0; r < 12; ++r) { // a row of the tile is 128 bytes: 2 lines, 3 when not aligned
        MENSURFLOW_PREFETCH_WRITE(c + r * ldc);
        MENSURFLOW_PREFETCH_WRITE(c + r * ldc + 16);
        MENSURFLOW_PREFETCH_WRITE(c + r * ldc + 31);
    }
#define MENSURFLOW_ROW_512(r) __m512 c##r##0 = _mm512_setzero_ps(), c##r##1 = _mm512_setzero_ps();
    MENSURFLOW_ROW_512(0)
    MENSURFLOW_ROW_512(1)
    MENSURFLOW_ROW_512(2)
    MENSURFLOW_ROW_512(3)
    MENSURFLOW_ROW_512(4)
    MENSURFLOW_ROW_512(5)
    MENSURFLOW_ROW_512(6)
    MENSURFLOW_ROW_512(7)
    MENSURFLOW_ROW_512(8)
    MENSURFLOW_ROW_512(9)
    MENSURFLOW_ROW_512(10)
    MENSURFLOW_ROW_512(11)
#undef MENSURFLOW_ROW_512

    for (std::int64_t p = 0; p < kc; ++p) {
        const __m512 b0 = _mm512_loadu_ps(pb);
        const __m512 b1 = _mm512_loadu_ps(pb + 16);
#define MENSURFLOW_FMA_512(r)                                                                      \
    {                                                                                              \
        const __m512 a = _mm512_set1_ps(pa[r]);                                                    \
        c##r##0 = _mm512_fmadd_ps(a, b0, c##r##0);                                                 \
        c##r##1 = _mm512_fmadd_ps(a, b1, c##r##1);                                                 \
    }
        MENSURFLOW_FMA_512(0)
        MENSURFLOW_FMA_512(1)
        MENSURFLOW_FMA_512(2)
        MENSURFLOW_FMA_512(3)
        MENSURFLOW_FMA_512(4)
        MENSURFLOW_FMA_512(5)
        MENSURFLOW_FMA_512(6)
        MENSURFLOW_FMA_512(7)
        MENSURFLOW_FMA_512(8)
        MENSURFLOW_FMA_512(9)
        MENSURFLOW_FMA_512(10)
        MENSURFLOW_FMA_512(11)
#undef MENSURFLOW_FMA_512
        pa += 12;
        pb += 32;
    }

#define MENSURFLOW_STORE_512(r)                                                                    \
    {                                                                                              \
        float* row = c + (r) * ldc;                                                                \
        if (accumulate) {                                                                          \
            c##r##0 = _mm512_add_ps(c##r##0, _mm512_loadu_ps(row));                               \
            c##r##1 = _mm512_add_ps(c##r##1, _mm512_loadu_ps(row + 16));                          \
        }                                                                                          \
        _mm512_storeu_ps(row, c##r##0);                                                            \
        _mm512_storeu_ps(row + 16, c##r##1);                                                       \
    }
    MENSURFLOW_STORE_512(0)
    MENSURFLOW_STORE_512(1)
    MENSURFLOW_STORE_512(2)
    MENSURFLOW_STORE_512(3)
    MENSURFLOW_STORE_512(4)
    MENSURFLOW_STORE_512(5)
    MENSURFLOW_STORE_512(6)
    MENSURFLOW_STORE_512(7)
    MENSURFLOW_STORE_512(8)
    MENSURFLOW_STORE_512(9)
    MENSURFLOW_STORE_512(10)
    MENSURFLOW_STORE_512(11)
#undef MENSURFLOW_STORE_512
}

} // namespace mensurflow::cpu::detail
