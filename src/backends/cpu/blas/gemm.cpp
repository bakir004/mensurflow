// gemm on the CPU: out = alpha·op(A)·op(B) + beta·C. By default the system BLAS (cblas.hpp); otherwise our
// tiled kernel, OpenMP on `threads` threads (1 = single-threaded), with its micro-kernel in a SIMD version
// (`omp simd`) and a scalar one.
#include "backends/cpu/backend.hpp"
#include "backends/cpu/cblas.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <vector>

namespace mensurflow {

// out = alpha·op(A)·op(B) + beta·C, with out a new row-major [m, n] buffer.
struct CpuGemm {
    int64_t m = 0, n = 0, k = 0;
    const float* a = nullptr; // op(A)[i, p] = a[i * a_row + p * a_col]
    int64_t a_row = 0, a_col = 0;
    const float* b = nullptr; // op(B)[p, j] = b[p * b_row + j * b_col]
    int64_t b_row = 0, b_col = 0;
    const float* c = nullptr;     // C[i, j] = c[i * c_row + j * c_col]; c_row = 0 for one row added to all.
    int64_t c_row = 0, c_col = 0; // null when beta = 0: C is not read.
    float alpha = 1, beta = 0;
    float* out = nullptr;
};

// Our kernel, tiled for the caches and the registers (the same plan as BLIS, written with plain loops):
//   - out is cut into MC × NC tiles, which the threads share (`omp for`); each tile walks k in steps of KC.
//   - For each step, the tile copies ("packs") its MC × KC block of op(A) and KC × NC block of op(B) into
//     contiguous panels, zero-padded to whole micro-tiles. The copies cost 1/NC and 1/MC of the arithmetic,
//     and after them every view (transposed, strided) is read the same way: contiguous, in order, unchecked.
//   - The micro-kernel computes an MR × NR block of the tile with its results in registers (4 × 16 floats:
//     16 NEON or 8 AVX registers), so each value of B loaded feeds MR multiply-adds, and each of A NR.
// The block sizes fit an A block (64 KB) in a core's L1/L2 and a B block (128 KB) in its L2.
constexpr int64_t MR = 4, NR = 16;      // the micro-tile, in registers
constexpr int64_t MC = 64, NC = 128, KC = 256; // the cache blocks; MC a multiple of MR, NC of NR

static int64_t round_up(int64_t x, int64_t to) { return (x + to - 1) / to * to; }

// Ap[(r / MR) * MR * kc + p * MR + r % MR] = alpha·op(A)[i0 + r, p0 + p]: MR rows side by side per step of k.
static void pack_a(const CpuGemm& g, int64_t i0, int64_t rows, int64_t p0, int64_t kc, float* ap) {
    for (int64_t r0 = 0; r0 < round_up(rows, MR); r0 += MR) {
        for (int64_t p = 0; p < kc; ++p) {
            for (int64_t r = 0; r < MR; ++r) {
                const int64_t i = r0 + r;
                *ap++ = i < rows ? g.alpha * g.a[(i0 + i) * g.a_row + (p0 + p) * g.a_col] : 0.0f;
            }
        }
    }
}

// Bp[(c / NR) * NR * kc + p * NR + c % NR] = op(B)[p0 + p, j0 + c]: NR columns side by side per step of k.
static void pack_b(const CpuGemm& g, int64_t p0, int64_t kc, int64_t j0, int64_t cols, float* bp) {
    for (int64_t c0 = 0; c0 < round_up(cols, NR); c0 += NR) {
        for (int64_t p = 0; p < kc; ++p) {
            for (int64_t c = 0; c < NR; ++c) {
                const int64_t j = c0 + c;
                *bp++ = j < cols ? g.b[(p0 + p) * g.b_row + (j0 + j) * g.b_col] : 0.0f;
            }
        }
    }
}

// out[0..rows, 0..cols] (row stride ldo) += the MR × NR product of a packed A strip and B strip, kc deep.
template <bool simd>
static void micro_kernel(const float* ap, const float* bp, int64_t kc, float* out, int64_t ldo, int64_t rows,
                         int64_t cols) {
    float acc[MR][NR] = {};
    for (int64_t p = 0; p < kc; ++p) {
        const float* a = ap + p * MR;
        const float* b = bp + p * NR;
        for (int64_t r = 0; r < MR; ++r) {
            if constexpr (simd) {
#pragma omp simd
                for (int64_t c = 0; c < NR; ++c) {
                    acc[r][c] += a[r] * b[c];
                }
            } else {
                MF_NO_VECTORIZE
                for (int64_t c = 0; c < NR; ++c) {
                    acc[r][c] += a[r] * b[c];
                }
            }
        }
    }
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            out[r * ldo + c] += acc[r][c];
        }
    }
}

template <bool simd>
static void gemm(const CpuGemm& g, int threads) {
    const int64_t tiles_m = (g.m + MC - 1) / MC, tiles_n = (g.n + NC - 1) / NC;
#pragma omp parallel num_threads(threads)
    {
        std::vector<float> ap(size_t(MC * KC)), bp(size_t(NC * KC)); // this thread's panels
#pragma omp for collapse(2) schedule(dynamic)
        for (int64_t ti = 0; ti < tiles_m; ++ti) {
            for (int64_t tj = 0; tj < tiles_n; ++tj) {
                const int64_t i0 = ti * MC, j0 = tj * NC;
                const int64_t rows = std::min(MC, g.m - i0), cols = std::min(NC, g.n - j0);
                for (int64_t i = 0; i < rows; ++i) { // the tile starts as beta·C, or 0
                    float* o = g.out + (i0 + i) * g.n + j0;
                    for (int64_t j = 0; j < cols; ++j) {
                        o[j] = g.c ? g.beta * g.c[(i0 + i) * g.c_row + (j0 + j) * g.c_col] : 0.0f;
                    }
                }
                for (int64_t p0 = 0; p0 < g.k; p0 += KC) {
                    const int64_t kc = std::min(KC, g.k - p0);
                    pack_a(g, i0, rows, p0, kc, ap.data());
                    pack_b(g, p0, kc, j0, cols, bp.data());
                    for (int64_t r0 = 0; r0 < rows; r0 += MR) {
                        for (int64_t c0 = 0; c0 < cols; c0 += NR) {
                            micro_kernel<simd>(ap.data() + r0 * kc, bp.data() + c0 * kc, kc,
                                               g.out + (i0 + r0) * g.n + j0 + c0, g.n, std::min(MR, rows - r0),
                                               std::min(NR, cols - c0));
                        }
                    }
                }
            }
        }
    }
}

#if MENSURFLOW_HAS_CBLAS
// How BLAS reads op(X) [rows, cols], where op(X)[i, j] = x[i * row + j * col]: row-major with leading
// dimension `row` (col = 1), or the transpose of a row-major matrix with leading dimension `col` (row = 1).
// False for any other view.
static bool blas_layout(int64_t row, int64_t col, int64_t rows, int64_t cols, CBLAS_TRANSPOSE& trans, int& ld) {
    if (col == 1 && row >= std::max<int64_t>(cols, 1) && row <= INT_MAX) {
        trans = CblasNoTrans, ld = int(row);
        return true;
    }
    if (row == 1 && col >= std::max<int64_t>(rows, 1) && col <= INT_MAX) {
        trans = CblasTrans, ld = int(col);
        return true;
    }
    return false;
}

// out = alpha·op(A)·op(B) + beta·C with the system BLAS: out starts as C, and BLAS adds the product in place.
// False when BLAS cannot read a view or the sizes pass its 32-bit integers; nothing is written then.
static bool blas_gemm(const CpuGemm& g) {
    CBLAS_TRANSPOSE ta, tb;
    int lda = 0, ldb = 0;
    if (g.m > INT_MAX || g.n > INT_MAX || g.k > INT_MAX || !blas_layout(g.a_row, g.a_col, g.m, g.k, ta, lda) ||
        !blas_layout(g.b_row, g.b_col, g.k, g.n, tb, ldb)) {
        return false;
    }
    if (g.c) {
        for (int64_t i = 0; i < g.m; ++i) { // a row of C (c_row = 0: the same row) into a row of out
            float* o = g.out + i * g.n;
            const float* c = g.c + i * g.c_row;
            if (g.c_col == 1) {
                std::memcpy(o, c, size_t(g.n) * sizeof(float));
            } else {
                for (int64_t j = 0; j < g.n; ++j) {
                    o[j] = c[j * g.c_col];
                }
            }
        }
    }
    cblas_sgemm(CblasRowMajor, ta, tb, int(g.m), int(g.n), int(g.k), g.alpha, g.a, lda, g.b, ldb,
                g.c ? g.beta : 0.0f, g.out, int(std::max<int64_t>(g.n, 1)));
    return true;
}
#endif

Tensor cpu_gemm(const Tensor& a, const Tensor& b, const Tensor* c, const GemmParams& what, const GemmKernel& how) {
    CpuGemm g;
    // A transpose is only a swap of strides: no copy.
    g.m = what.trans_a ? a.shape[1] : a.shape[0];
    g.k = what.trans_a ? a.shape[0] : a.shape[1];
    g.n = what.trans_b ? b.shape[0] : b.shape[1];
    g.a = data<float>(a);
    g.a_row = what.trans_a ? a.strides[1] : a.strides[0];
    g.a_col = what.trans_a ? a.strides[0] : a.strides[1];
    g.b = data<float>(b);
    g.b_row = what.trans_b ? b.strides[1] : b.strides[0];
    g.b_col = what.trans_b ? b.strides[0] : b.strides[1];
    if (c && what.beta != 0) { // with beta = 0, C is not read (BLAS: even NaNs in C do not matter)
        g.c = data<float>(*c);
        g.c_row = rank(*c) == 2 ? c->strides[0] : 0;
        g.c_col = c->strides[size_t(rank(*c) - 1)];
    }
    g.alpha = what.alpha;
    g.beta = what.beta;
    Tensor out = empty({g.m, g.n});
    g.out = data<float>(out);
    if (g.m == 0 || g.n == 0) {
        return out;
    }
#if MENSURFLOW_HAS_CBLAS
    if (how.threads == 0 && how.simd == Toggle::unset && blas_gemm(g)) {
        return out;
    }
#endif

    // A thread per 64 K multiply-adds: a 64³ product on 4 threads, 512³ and up on all of them.
    const int threads = how.threads != 0 ? how.threads : cpu_default_threads(g.m * g.n * g.k, int64_t(1) << 16);
    how.simd == Toggle::off ? gemm<false>(g, threads) : gemm<true>(g, threads);
    return out;
}

} // namespace mensurflow
