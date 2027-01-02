// out = alpha·op(A)·op(B) + beta·C on Apple GPUs' SIMD-group matrix units (MSL with MF_SIMDGROUP_MATRIX
// only: CUDA has cuBLAS, Vulkan its own gemm.comp, and other Metal GPUs MPS). f32, computed in f32.
// Element (i, j) of op(A) is a[a_off + i·a_row + j·a_col] (a transpose swaps the two strides), likewise B
// and C (has_c 0: no C; a bias row has c_row 0); matrix z of a batch is a_batch, b_batch elements on, and
// out is contiguous [batch, m, n]. With k_split > 0, k is cut into slices of k_split (a multiple of 16):
// matrix z of out is then slice z % slices of batch z / slices, and the caller adds the slices up.
//
// A workgroup of 256 threads (8 SIMD-groups) computes a 64 × 64 tile of out, `count` tiles in all. k is
// walked 16 deep: each step, the 64 × 16 slice of op(A) and the 16 × 64 slice of op(B) go from memory into
// shared memory, each stored k-major, while the next step's values are already on their way into registers.
// A thread loads along whichever stride of an operand is 1, so neighbouring threads read neighbouring
// addresses for a transposed operand too, and no transpose is ever copied; the shared rows are padded (66
// words, 2 mod 32) so its stores do not meet in one bank. SIMD-group s multiplies rows (s / 4)·32 ... + 32
// by columns (s % 4)·16 ... + 16 as 4 × 2 blocks of 8 × 8 (more blocks spill its registers).
//
// OP specializes the pipeline: bit 0 when m, n and k are multiples of 64, 64 and 16 (no bounds checks), bit 1
// when A is loaded along k (a_col 1), bit 2 when B is (b_row 1).
#if MF_PART == 1

struct GemmParams {
    u32 m, n, k, a_off, a_row, a_col, b_off, b_row, b_col, c_off, c_row, c_col, has_c;
    f32 alpha, beta;
    u32 a_batch, b_batch, count, k_split;
};

#define MF_GS 66 // a shared row: 64 values and a pad

#elif MF_PART == 2
MF_IN(0, f32, a_)
MF_IN(1, f32, b_)
MF_IN(2, f32, c_)
MF_OUT(3, f32, out_)
MF_PARAMS(GemmParams)

#elif MF_PART == 3
MF_SHARED(f32, tile_a, 1056) // [16 k][MF_GS]: op(A)'s 64 rows
MF_SHARED(f32, tile_b, 1056) // [16 k][MF_GS]: op(B)'s 64 columns

#elif MF_PART == 4
#if !defined(MF_SIMDGROUP_MATRIX)
#error "gemm.h runs on the SIMD-group matrix units only"
#endif
const u32 tiles_m = (p.m + 63u) / 64u, tiles_n = (p.n + 63u) / 64u;
// Which element of each slice this thread loads, r = 0..3: (row lr + r·sr, k lk + r·sk) of op(A)'s
// 64 × 16 slice, along k when A's rows are contiguous (a_col 1) and along the rows otherwise; likewise
// (k, column) of op(B)'s 16 × 64 slice.
const bool aligned = (OP & 1) != 0, a_along_k = (OP & 2) != 0, b_along_k = (OP & 4) != 0;
const u32 a_r = a_along_k ? LID / 16u : LID % 64u, a_k = a_along_k ? LID % 16u : LID / 64u;
const u32 a_sr = a_along_k ? 16u : 0u, a_sk = a_along_k ? 0u : 4u;
const u32 b_c = b_along_k ? LID / 16u : LID % 64u, b_k = b_along_k ? LID % 16u : LID / 64u;
const u32 b_sc = b_along_k ? 16u : 0u, b_sk = b_along_k ? 0u : 4u;
const u32 sg_r = (MF_SG_ID / 4u) * 32u, sg_c = (MF_SG_ID % 4u) * 16u;
for (u32 tile = WG; tile < p.count; tile += GROUPS) {
    const u32 col0 = (tile % tiles_n) * 64u, row0 = ((tile / tiles_n) % tiles_m) * 64u, z = tile / (tiles_n * tiles_m);
    const u32 slices = p.k_split == 0u ? 1u : (p.k + p.k_split - 1u) / p.k_split;
    const u32 batch = z / slices, k_begin = (z % slices) * p.k_split;
    const u32 k_end = p.k_split == 0u ? p.k : min(p.k, k_begin + p.k_split);
    const u32 a_base = p.a_off + batch * p.a_batch, b_base = p.b_off + batch * p.b_batch;
    f32 av[4], bv[4];
#define MF_GEMM_LOAD(k0)                                                                          \
    {                                                                                             \
        for (u32 r = 0u; r < 4u; ++r) {                                                           \
            const u32 i = row0 + a_r + r * a_sr, q = (k0) + a_k + r * a_sk;                       \
            av[r] = aligned || (i < p.m && q < k_end) ? a_[a_base + i * p.a_row + q * p.a_col] : 0.0f;          \
            const u32 j = col0 + b_c + r * b_sc, qb = (k0) + b_k + r * b_sk;                      \
            bv[r] = aligned || (j < p.n && qb < k_end) ? b_[b_base + qb * p.b_row + j * p.b_col] : 0.0f;        \
        }                                                                                         \
    }
    MF_GEMM_LOAD(k_begin)
    simdgroup_float8x8 acc[4][2];
    for (u32 i = 0u; i < 4u; ++i) {
        for (u32 j = 0u; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    for (u32 k0 = k_begin; k0 < k_end; k0 += 16u) {
        for (u32 r = 0u; r < 4u; ++r) {
            tile_a[(a_k + r * a_sk) * u32(MF_GS) + a_r + r * a_sr] = av[r];
            tile_b[(b_k + r * b_sk) * u32(MF_GS) + b_c + r * b_sc] = bv[r];
        }
        BARRIER;
        if (k0 + 16u < k_end) { // in flight while the slices are multiplied
            MF_GEMM_LOAD(k0 + 16u)
        }
        for (u32 kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 bm[2];
            for (u32 j = 0u; j < 2u; ++j) { // [8 k][8 columns]
                simdgroup_load(bm[j], &tile_b[kk * u32(MF_GS) + sg_c + 8u * j], ulong(MF_GS));
            }
            for (u32 i = 0u; i < 4u; ++i) { // [8 rows][8 k]: the k-major slice read transposed
                simdgroup_float8x8 am;
                simdgroup_load(am, &tile_a[kk * u32(MF_GS) + sg_r + 8u * i], ulong(MF_GS), ulong2(0, 0), true);
                for (u32 j = 0u; j < 2u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], am, bm[j], acc[i][j]);
                }
            }
        }
        BARRIER;
    }
#undef MF_GEMM_LOAD
    // Each 8 × 8 block goes through this SIMD-group's 64 floats of tile_a, free after the last barrier.
    threadgroup f32* stage = &tile_a[MF_SG_ID * 64u];
    const u32 out_base = z * p.m * p.n;
    for (u32 i = 0u; i < 4u; ++i) {
        for (u32 j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], stage, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (u32 e = MF_LANE; e < 64u; e += 32u) {
                const u32 row = row0 + sg_r + 8u * i + e / 8u, col = col0 + sg_c + 8u * j + e % 8u;
                if (aligned || (row < p.m && col < p.n)) {
                    const f32 start = p.has_c != 0u ? p.beta * c_[p.c_off + row * p.c_row + col * p.c_col] : 0.0f;
                    out_[out_base + row * p.n + col] = p.alpha * stage[e] + start;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    BARRIER; // tile_a is the next tile's again
}
#endif
