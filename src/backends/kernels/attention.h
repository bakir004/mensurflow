// Fused attention on Apple GPUs' SIMD-group matrix units (MSL with MF_SIMDGROUP_MATRIX only; other GPUs run
// gemm, softmax and gemm): out[b] = softmax(scale · q[b] · k[b]ᵀ) · v[b] for the contiguous q [batch, l, d],
// k [batch, s, d] and v [batch, s, dv] into the contiguous out [batch, l, dv], d and dv at most 64. With
// causal, query i sees key j only if j <= i + shift (shift = s - l). A query that sees no key gets 0 / 0 =
// NaN, as softmax of a row of -inf does on the CPU. f32.
//
// The scores are never stored (flash attention). A workgroup of BLOCK / 32 SIMD-groups (8 with 256 threads)
// takes 8 queries per SIMD-group, whose scaled values it keeps in registers as 8 × 8 matrices, and walks the
// keys 32 at a time (more queries per workgroup read each key and value tile from memory fewer times):
//   1. the key and value tiles go into shared memory, read along d (coalesced);
//   2. each SIMD-group multiplies its queries by the key tile, read transposed (no copy), into 8 × 32 scores;
//   3. the softmax works on the scores where they are, in the matrices' registers. A lane holds 2 elements of
//      each 8 × 8 matrix, (MF_ATT_ROW, MF_ATT_COLUMN) and the next column, so the 4 lanes that differ in
//      bits 1 and 8 of their index hold one row: its max and sum take two shuffles, and its running max and
//      sum stay in those lanes' registers. This is how Apple7 and later GPUs lay the matrices out (as MLX
//      relies on too); the parity tests would catch a GPU that did otherwise;
//   4. the output, 8 × dv in registers, is rescaled in place to the new max, then gets probabilities · values,
//      the probabilities being the score matrices themselves.
// With causal, the tiles past the workgroup's last visible key are skipped, which halves the work.
//
// OP specializes the pipeline with d's and dv's numbers of 8-wide blocks, OP = d8 + 16 · dv8, so the loops
// over them can unroll (MF_UNROLL).
#if MF_PART == 1

struct AttentionParams {
    u32 batch, l, s, d, dv, causal;
    int shift;
    f32 scale;
};

#define MF_ATT_STRIDE 68u // a shared row of the key and value tiles: 64 values and a pad
#define MF_ATT_ROW(lane) (((lane) / 4u & 4u) + (lane) / 2u % 4u)
#define MF_ATT_COLUMN(lane) (((lane) / 4u & 2u) * 2u + (lane) % 2u * 2u)
// Every loop over register matrices is unrolled: indexed at run time, they would live in memory.
#define MF_UNROLL _Pragma("clang loop unroll(full)")

#elif MF_PART == 2
MF_IN(0, f32, q_)
MF_IN(1, f32, k_)
MF_IN(2, f32, v_)
MF_OUT(3, f32, out_)
MF_PARAMS(AttentionParams)

#elif MF_PART == 3
// [32][MF_ATT_STRIDE] the key tile, then [32][MF_ATT_STRIDE] the value tile; first the query tile, [BLOCK / 4]
// [MF_ATT_STRIDE] (BLOCK at most 256).
MF_SHARED(f32, tiles, 4352)

#elif MF_PART == 4
#if !defined(MF_SIMDGROUP_MATRIX)
#error "attention.h runs on the SIMD-group matrix units only"
#endif
const u32 d8 = u32(OP) % 16u, dv8 = u32(OP) / 16u; // 8-wide blocks of d and dv
const u32 row = MF_ATT_ROW(MF_LANE), column = MF_ATT_COLUMN(MF_LANE);
const u32 rows = BLOCK / 4u; // the workgroup's queries, 8 per SIMD-group
threadgroup f32* keys = &tiles[0];
threadgroup f32* values = &tiles[32u * MF_ATT_STRIDE];
const u32 row_blocks = (p.l + rows - 1u) / rows;
for (u32 work = WG; work < p.batch * row_blocks; work += GROUPS) {
    const u32 b = work / row_blocks, i0 = (work % row_blocks) * rows;
    const u32 k_base = b * p.s * p.d, v_base = b * p.s * p.dv;
    // The scaled query tile, through the key tile's shared memory; rows past l and columns past d are 0.
    for (u32 e = LID; e < rows * d8 * 8u; e += BLOCK) {
        const u32 i = e / (d8 * 8u), c = e % (d8 * 8u);
        tiles[i * MF_ATT_STRIDE + c] = i0 + i < p.l && c < p.d ? p.scale * q_[(b * p.l + i0 + i) * p.d + c] : 0.0f;
    }
    BARRIER;
    simdgroup_float8x8 query[8], out[8];
    MF_UNROLL
    for (u32 c = 0u; c < d8; ++c) {
        simdgroup_load(query[c], &tiles[MF_SG_ID * 8u * MF_ATT_STRIDE + c * 8u], ulong(MF_ATT_STRIDE));
    }
    MF_UNROLL
    for (u32 c = 0u; c < dv8; ++c) {
        out[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    f32 running_max = -INFINITY, running_sum = 0.0f;
    const int my_query = int(i0 + MF_SG_ID * 8u + row);
    u32 key_end = p.s;
    if (p.causal != 0u) {
        key_end = u32(min(max(int(i0 + rows) + p.shift, 0), int(p.s)));
    }
    for (u32 j0 = 0u; j0 < key_end; j0 += 32u) {
        BARRIER; // the query tile, or the last tiles, are used up
        for (u32 e = LID; e < 32u * d8 * 8u; e += BLOCK) {
            const u32 j = e / (d8 * 8u), c = e % (d8 * 8u);
            keys[j * MF_ATT_STRIDE + c] = j0 + j < p.s && c < p.d ? k_[k_base + (j0 + j) * p.d + c] : 0.0f;
        }
        for (u32 e = LID; e < 32u * dv8 * 8u; e += BLOCK) {
            const u32 j = e / (dv8 * 8u), c = e % (dv8 * 8u);
            values[j * MF_ATT_STRIDE + c] = j0 + j < p.s && c < p.dv ? v_[v_base + (j0 + j) * p.dv + c] : 0.0f;
        }
        BARRIER;
        simdgroup_float8x8 score[4]; // keys kb·8 ... + 8
        MF_UNROLL
        for (u32 kb = 0u; kb < 4u; ++kb) {
            score[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            MF_UNROLL
            for (u32 c = 0u; c < d8; ++c) {
                simdgroup_float8x8 key_block; // [8 of d][8 keys]: the key rows read transposed
                simdgroup_load(key_block, &keys[kb * 8u * MF_ATT_STRIDE + c * 8u], ulong(MF_ATT_STRIDE), ulong2(0, 0), true);
                simdgroup_multiply_accumulate(score[kb], query[c], key_block, score[kb]);
            }
        }
        // This lane's 8 scores of its row, masked; the row's max over the 4 lanes that hold it.
        f32 tile_max = -INFINITY;
        MF_UNROLL
        for (u32 kb = 0u; kb < 4u; ++kb) {
            MF_UNROLL
            for (u32 x = 0u; x < 2u; ++x) {
                const int j = int(j0 + kb * 8u + column + x);
                if (j >= int(p.s) || (p.causal != 0u && j > my_query + p.shift)) {
                    score[kb].thread_elements()[x] = -INFINITY;
                }
                tile_max = max(tile_max, score[kb].thread_elements()[x]);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
        const f32 new_max = max(running_max, tile_max);
        const f32 rescale = new_max == -INFINITY ? 1.0f : mf_exp(running_max - new_max);
        f32 tile_sum = 0.0f;
        MF_UNROLL
        for (u32 kb = 0u; kb < 4u; ++kb) {
            MF_UNROLL
            for (u32 x = 0u; x < 2u; ++x) {
                const f32 v = score[kb].thread_elements()[x];
                const f32 pr = v == -INFINITY ? 0.0f : mf_exp(v - new_max);
                score[kb].thread_elements()[x] = pr;
                tile_sum += pr;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
        tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
        running_sum = running_sum * rescale + tile_sum;
        running_max = new_max;
        MF_UNROLL
        for (u32 c = 0u; c < dv8; ++c) {
            out[c].thread_elements() *= rescale;
        }
        MF_UNROLL
        for (u32 kb = 0u; kb < 4u; ++kb) {
            MF_UNROLL
            for (u32 c = 0u; c < dv8; ++c) {
                simdgroup_float8x8 value_block; // [8 keys][8 of dv]
                simdgroup_load(value_block, &values[kb * 8u * MF_ATT_STRIDE + c * 8u], ulong(MF_ATT_STRIDE));
                simdgroup_multiply_accumulate(out[c], score[kb], value_block, out[c]);
            }
        }
    }
    // out / sum, straight from the registers: each lane writes its 2 elements of each matrix.
    const u32 i = i0 + MF_SG_ID * 8u + row;
    MF_UNROLL
    for (u32 c = 0u; c < dv8; ++c) {
        MF_UNROLL
        for (u32 x = 0u; x < 2u; ++x) {
            const u32 col = c * 8u + column + x;
            if (i < p.l && col < p.dv) {
                out_[(b * p.l + i) * p.dv + col] = out[c].thread_elements()[x] / running_sum;
            }
        }
    }
    BARRIER; // the tiles are read before the next work item's query tile
}
#endif
