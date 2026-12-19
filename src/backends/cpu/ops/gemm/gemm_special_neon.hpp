// The NEON versions of the packed GEMM's two special paths (gemm_packed.cpp), for 64-bit ARM. They
// do what the AVX2 versions next to them in gemm_packed.cpp do, with 4-float vectors:
//   - one row times a matrix (a network evaluated on one sample): B is read once, in place, instead
//     of being packed for a tile that has one of its eight rows filled;
//   - one row times a prepacked B (12-column panels of pack_b_f32);
//   - an output narrower than a tile (a classifier head with 10 classes): every element of C is a
//     dot product along the depth, so no lane computes a column that does not exist.
// On the M3 Pro these products went through the packed kernel (docs/benchmarks/bakir-m3pro-2026-12-02.md):
// 1 x 512 x 784 ran at 1-2 GFLOP/s (0.22x OpenBLAS), 64 x 10 x 512 at 7 (0.58x).
//
// NOT MEASURED on ARM yet; checked for correctness by an emulation of the intrinsics on x86.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#ifndef MENSURFLOW_KERNEL_EMULATION // the kernel tests include an emulation of the intrinsics
#include <arm_neon.h>
#endif

namespace mensurflow::cpu::detail {

// The width of the prepacked B panels row_times_packed_neon reads (the 8 x 12 kernel's).
constexpr std::int64_t neon_row_packed_nr = 12;

inline float32x4_t neon_gather4(const float* a, std::int64_t stride) {
    const float values[4] = {a[0], a[stride], a[2 * stride], a[3 * stride]};
    return vld1q_f32(values);
}

// c[0..n) = sum over p of a[p * csa] * B[p, :], the rows of B rsb floats apart. Four rows of B per
// pass over a block of C that stays in L1; the products are added in increasing p.
inline void row_times_matrix_neon(const float* a, std::int64_t csa, const float* b,
                                  std::int64_t rsb, float* c, std::int64_t n, std::int64_t k) {
    constexpr std::int64_t block = 2048; // 8 KB of C
    for (std::int64_t j0 = 0; j0 < n; j0 += block) {
        const std::int64_t cols = std::min(block, n - j0);
        float* const out = c + j0;
        std::fill(out, out + cols, 0.0f);
        std::int64_t p = 0;
        for (; p + 4 <= k; p += 4) {
            const float32x4_t av = neon_gather4(a + p * csa, csa);
            const float a0 = a[p * csa], a1 = a[(p + 1) * csa], a2 = a[(p + 2) * csa],
                        a3 = a[(p + 3) * csa];
            const float* const b0 = b + p * rsb + j0;
            const float* const b1 = b0 + rsb;
            const float* const b2 = b1 + rsb;
            const float* const b3 = b2 + rsb;
            std::int64_t j = 0;
            for (; j + 16 <= cols; j += 16) {
                float32x4_t x0 = vld1q_f32(out + j), x1 = vld1q_f32(out + j + 4);
                float32x4_t x2 = vld1q_f32(out + j + 8), x3 = vld1q_f32(out + j + 12);
                x0 = vfmaq_laneq_f32(x0, vld1q_f32(b0 + j), av, 0);
                x1 = vfmaq_laneq_f32(x1, vld1q_f32(b0 + j + 4), av, 0);
                x2 = vfmaq_laneq_f32(x2, vld1q_f32(b0 + j + 8), av, 0);
                x3 = vfmaq_laneq_f32(x3, vld1q_f32(b0 + j + 12), av, 0);
                x0 = vfmaq_laneq_f32(x0, vld1q_f32(b1 + j), av, 1);
                x1 = vfmaq_laneq_f32(x1, vld1q_f32(b1 + j + 4), av, 1);
                x2 = vfmaq_laneq_f32(x2, vld1q_f32(b1 + j + 8), av, 1);
                x3 = vfmaq_laneq_f32(x3, vld1q_f32(b1 + j + 12), av, 1);
                x0 = vfmaq_laneq_f32(x0, vld1q_f32(b2 + j), av, 2);
                x1 = vfmaq_laneq_f32(x1, vld1q_f32(b2 + j + 4), av, 2);
                x2 = vfmaq_laneq_f32(x2, vld1q_f32(b2 + j + 8), av, 2);
                x3 = vfmaq_laneq_f32(x3, vld1q_f32(b2 + j + 12), av, 2);
                x0 = vfmaq_laneq_f32(x0, vld1q_f32(b3 + j), av, 3);
                x1 = vfmaq_laneq_f32(x1, vld1q_f32(b3 + j + 4), av, 3);
                x2 = vfmaq_laneq_f32(x2, vld1q_f32(b3 + j + 8), av, 3);
                x3 = vfmaq_laneq_f32(x3, vld1q_f32(b3 + j + 12), av, 3);
                vst1q_f32(out + j, x0);
                vst1q_f32(out + j + 4, x1);
                vst1q_f32(out + j + 8, x2);
                vst1q_f32(out + j + 12, x3);
            }
            for (; j + 4 <= cols; j += 4) {
                float32x4_t x = vld1q_f32(out + j);
                x = vfmaq_laneq_f32(x, vld1q_f32(b0 + j), av, 0);
                x = vfmaq_laneq_f32(x, vld1q_f32(b1 + j), av, 1);
                x = vfmaq_laneq_f32(x, vld1q_f32(b2 + j), av, 2);
                x = vfmaq_laneq_f32(x, vld1q_f32(b3 + j), av, 3);
                vst1q_f32(out + j, x);
            }
            for (; j < cols; ++j) {
                float x = out[j];
                x = std::fma(a0, b0[j], x);
                x = std::fma(a1, b1[j], x);
                x = std::fma(a2, b2[j], x);
                x = std::fma(a3, b3[j], x);
                out[j] = x;
            }
        }
        for (; p < k; ++p) {
            const float a0 = a[p * csa];
            const float* const b0 = b + p * rsb + j0;
            std::int64_t j = 0;
            for (; j + 4 <= cols; j += 4) {
                vst1q_f32(out + j, vfmaq_n_f32(vld1q_f32(out + j), vld1q_f32(b0 + j), a0));
            }
            for (; j < cols; ++j) {
                out[j] = std::fma(a0, b0[j], out[j]);
            }
        }
    }
}

// One row times a prepacked B (12-column panels, depth blocks of KC): panels [p0, p1) of C. Four
// sets of three accumulators take every fourth depth step each, so no addition waits for the one
// before it; they are added up at the end of each depth block.
inline void row_times_packed_neon(const float* a, std::int64_t csa, const float* pre,
                                  std::int64_t KC, std::int64_t n_padded, std::int64_t p0,
                                  std::int64_t p1, float* c, std::int64_t n, std::int64_t k) {
    constexpr std::int64_t nr = neon_row_packed_nr;
    for (std::int64_t panel = p0; panel < p1; ++panel) {
        float32x4_t r0 = vdupq_n_f32(0.0f), r1 = r0, r2 = r0;
        for (std::int64_t pc = 0; pc < k; pc += KC) {
            const std::int64_t kc = std::min(KC, k - pc);
            const float* const pb = pre + (pc / KC) * KC * n_padded + panel * kc * nr;
            const float* const row = a + pc * csa;
            float32x4_t x0 = vdupq_n_f32(0.0f), x1 = x0, x2 = x0, x3 = x0;
            float32x4_t y0 = x0, y1 = x0, y2 = x0, y3 = x0;
            float32x4_t z0 = x0, z1 = x0, z2 = x0, z3 = x0;
            std::int64_t p = 0;
            for (; p + 4 <= kc; p += 4) {
                const float32x4_t av = neon_gather4(row + p * csa, csa);
                const float* const q = pb + p * nr;
                x0 = vfmaq_laneq_f32(x0, vld1q_f32(q), av, 0);
                y0 = vfmaq_laneq_f32(y0, vld1q_f32(q + 4), av, 0);
                z0 = vfmaq_laneq_f32(z0, vld1q_f32(q + 8), av, 0);
                x1 = vfmaq_laneq_f32(x1, vld1q_f32(q + 12), av, 1);
                y1 = vfmaq_laneq_f32(y1, vld1q_f32(q + 16), av, 1);
                z1 = vfmaq_laneq_f32(z1, vld1q_f32(q + 20), av, 1);
                x2 = vfmaq_laneq_f32(x2, vld1q_f32(q + 24), av, 2);
                y2 = vfmaq_laneq_f32(y2, vld1q_f32(q + 28), av, 2);
                z2 = vfmaq_laneq_f32(z2, vld1q_f32(q + 32), av, 2);
                x3 = vfmaq_laneq_f32(x3, vld1q_f32(q + 36), av, 3);
                y3 = vfmaq_laneq_f32(y3, vld1q_f32(q + 40), av, 3);
                z3 = vfmaq_laneq_f32(z3, vld1q_f32(q + 44), av, 3);
            }
            for (; p < kc; ++p) {
                const float a0 = row[p * csa];
                const float* const q = pb + p * nr;
                x0 = vfmaq_n_f32(x0, vld1q_f32(q), a0);
                y0 = vfmaq_n_f32(y0, vld1q_f32(q + 4), a0);
                z0 = vfmaq_n_f32(z0, vld1q_f32(q + 8), a0);
            }
            r0 = vaddq_f32(r0, vaddq_f32(vaddq_f32(x0, x1), vaddq_f32(x2, x3)));
            r1 = vaddq_f32(r1, vaddq_f32(vaddq_f32(y0, y1), vaddq_f32(y2, y3)));
            r2 = vaddq_f32(r2, vaddq_f32(vaddq_f32(z0, z1), vaddq_f32(z2, z3)));
        }
        const std::int64_t j = panel * nr;
        if (j + nr <= n) {
            vst1q_f32(c + j, r0);
            vst1q_f32(c + j + 4, r1);
            vst1q_f32(c + j + 8, r2);
        } else { // the last panel is padded past n
            float last[nr];
            vst1q_f32(last, r0);
            vst1q_f32(last + 4, r1);
            vst1q_f32(last + 8, r2);
            std::copy(last, last + (n - j), c + j);
        }
    }
}

// ---- Narrow outputs -------------------------------------------------------------------------------

// R rows of A (rsa floats apart) times S columns of B (rows of bt, kpad floats apart, zero-padded
// to whole vectors), over a depth of kc: R * S sums in R * S registers (4 x 6 = 24 of the 32).
template <int R, int S>
void neon_dot_block(const float* a, std::int64_t rsa, const float* bt, std::int64_t kpad,
                    std::int64_t kc, float* c, std::int64_t ldc, bool accumulate) {
    float32x4_t acc[R][S];
    for (int r = 0; r < R; ++r) {
        for (int q = 0; q < S; ++q) {
            acc[r][q] = vdupq_n_f32(0.0f);
        }
    }
    const std::int64_t whole = kc / 4 * 4;
    std::int64_t p = 0;
    for (; p < whole; p += 4) {
        float32x4_t av[R];
        for (int r = 0; r < R; ++r) {
            av[r] = vld1q_f32(a + r * rsa + p);
        }
        for (int q = 0; q < S; ++q) {
            const float32x4_t bv = vld1q_f32(bt + q * kpad + p);
            for (int r = 0; r < R; ++r) {
                acc[r][q] = vfmaq_f32(acc[r][q], av[r], bv);
            }
        }
    }
    if (p < kc) { // the last, partial vector of A (bt is zero past kc)
        float32x4_t av[R];
        for (int r = 0; r < R; ++r) {
            float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (std::int64_t i = 0; p + i < kc; ++i) {
                part[i] = a[r * rsa + p + i];
            }
            av[r] = vld1q_f32(part);
        }
        for (int q = 0; q < S; ++q) {
            const float32x4_t bv = vld1q_f32(bt + q * kpad + p);
            for (int r = 0; r < R; ++r) {
                acc[r][q] = vfmaq_f32(acc[r][q], av[r], bv);
            }
        }
    }
    for (int r = 0; r < R; ++r) {
        for (int q = 0; q < S; ++q) {
            const float sum = vaddvq_f32(acc[r][q]);
            c[r * ldc + q] = accumulate ? c[r * ldc + q] + sum : sum;
        }
    }
}

using NeonDotFn = void (*)(const float*, std::int64_t, const float*, std::int64_t, std::int64_t,
                           float*, std::int64_t, bool);

template <int R> NeonDotFn neon_dot_block_for(std::int64_t cols) {
    switch (cols) {
    case 1:
        return neon_dot_block<R, 1>;
    case 2:
        return neon_dot_block<R, 2>;
    case 3:
        return neon_dot_block<R, 3>;
    case 4:
        return neon_dot_block<R, 4>;
    case 5:
        return neon_dot_block<R, 5>;
    default:
        return neon_dot_block<R, 6>;
    }
}

// At most this many columns of B at a time: four rows of A by six columns is 24 sums, plus four
// vectors of A and one of B, in the 32 registers.
constexpr std::int64_t neon_narrow_cols = 6;

// C[m, n] = A[m, k] * B[k, n] for n < 16, the rows of A contiguous along the depth. bt is scratch
// for n * round_up(min(k, kc_cap), 4) floats; kc_cap is a multiple of 4. The results differ from the
// packed kernel's in the last bits: each element is added up in four partial sums.
inline void gemm_narrow_neon(const float* a, std::int64_t rsa, const float* b, std::int64_t rsb,
                             std::int64_t csb, float* c, std::int64_t ldc, std::int64_t m,
                             std::int64_t n, std::int64_t k, float* bt, std::int64_t kc_cap) {
    const std::int64_t groups = (n + neon_narrow_cols - 1) / neon_narrow_cols;
    const std::int64_t group = (n + groups - 1) / groups; // 10 columns: 5 + 5
    for (std::int64_t pc = 0; pc < k; pc += kc_cap) {
        const std::int64_t kc = std::min(kc_cap, k - pc);
        const std::int64_t kpad = (kc + 3) / 4 * 4;
        for (std::int64_t j = 0; j < n; ++j) {
            float* const row = bt + j * kpad;
            const float* const source = b + pc * rsb + j * csb;
            for (std::int64_t p = 0; p < kc; ++p) {
                row[p] = source[p * rsb];
            }
            std::fill(row + kc, row + kpad, 0.0f);
        }
        const bool accumulate = pc > 0;
        std::int64_t i = 0;
        for (; i + 4 <= m; i += 4) {
            for (std::int64_t j = 0; j < n; j += group) {
                const std::int64_t cols = std::min(group, n - j);
                neon_dot_block_for<4>(cols)(a + i * rsa + pc, rsa, bt + j * kpad, kpad, kc,
                                            c + i * ldc + j, ldc, accumulate);
            }
        }
        for (; i < m; ++i) {
            for (std::int64_t j = 0; j < n; j += group) {
                const std::int64_t cols = std::min(group, n - j);
                neon_dot_block_for<1>(cols)(a + i * rsa + pc, rsa, bt + j * kpad, kpad, kc,
                                            c + i * ldc + j, ldc, accumulate);
            }
        }
    }
}

} // namespace mensurflow::cpu::detail
