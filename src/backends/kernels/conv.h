// 2-d convolution on the GPU (conv2d, conv1d through it, and the transposed convolutions), x [N, C, H, W]
// contiguous at x_off, out [N, O, Ho, Wo] contiguous, plus bias[o] if has_b. Padding is read as zeros by a
// bounds check, so it needs no copy. f32.
//   OP 0 direct: weight [O, C / groups, kh, kw] at w_off, a thread per 4 neighbouring outputs of a row
//        (their index decoded once, each weight loaded once for the 4), `count` such runs; for few output
//        channels per group (depthwise), where a gemm tile would be mostly empty.
//   OP 2 implicit gemm: the same convolution as the gemm W[g] [og, K] · patches(x) [K, Ho·Wo], K = cg·kh·kw,
//        with the patch matrix never written (below).
//   OP 3 transposed implicit gemm: weight [C, O / groups, kh, kw]; output pixel (oh, ow) gets x at
//        ih = (oh + ph - ky·dh) / sh wherever that divides. The output is split into sh × sw phases (oh % sh,
//        ow % sw): in one phase the same taps divide for every pixel, so each tile multiplies only those
//        (K = cg · taps of its phase), where spreading x with zeros would multiply sh·sw times as many.
//
// The implicit gemm: a workgroup of 256 threads computes a 64-channel × MF_CONV_PX-pixel tile of one phase
// of one (image, group); `count` is the number of workgroups to start, enough for 64-pixel tiles. K is
// walked 16 deep: each step, the 16 × 64 weights and the 16 × MF_CONV_PX inputs under the taps go from
// memory into shared memory (rows padded so no two threads of a subgroup store to one bank), while each
// thread already has the next step's values on their way into registers. The multiply is then 4 × 8
// outputs per thread in registers over 128-pixel tiles (12 shared reads for 32 multiply-adds), or on Apple
// GPUs (MF_SIMDGROUP_MATRIX) 4 × 2 blocks of 8 × 8 per SIMD-group on its matrix units over 64-pixel tiles
// (more blocks per SIMD-group spill its registers). A thread loads one k row of the inputs and one k column
// of the weights each step; their (channel, ky, kx) advance by 16 with carries instead of a division per
// element.
#if MF_PART == 1

struct ConvParams {
    u32 n, c, h, w, o, ho, wo, kh, kw, sh, sw, ph, pw, dh, dw, cg, og, x_off, w_off, b_off, has_b, count;
};

#if defined(MF_SIMDGROUP_MATRIX)
#define MF_CONV_PX 64
#else
#define MF_CONV_PX 128
#endif
#define MF_CONV_J (MF_CONV_PX / 16) // input pixels each thread loads per step
#define MF_TW 66  // a weights row in shared memory: 64 channels and a pad (2 mod 32 banks)
#define MF_TX 144 // an inputs row: 128 pixels and a pad (16 mod 32 banks)

// The first tap (of size) that lands on phase `phase` of a transposed convolution, the step between such taps
// and how many there are: taps ky with (phase + pad - ky·dilation) divisible by stride.
MF_FN u32 mf_phase_first(u32 phase, u32 pad, u32 dilation, u32 stride, u32 size, u32 step) {
    for (u32 k = 0u; k < step && k < size; ++k) {
        if ((phase + pad + stride * size * dilation - k * dilation) % stride == 0u) {
            return k;
        }
    }
    return size;
}
MF_FN u32 mf_phase_step(u32 dilation, u32 stride) {
    u32 a = dilation, b = stride;
    while (b != 0u) {
        const u32 t = a % b;
        a = b;
        b = t;
    }
    return stride / a;
}

#elif MF_PART == 2
MF_IN(0, f32, x_)
MF_IN(1, f32, w_)
MF_IN(2, f32, b_)
MF_OUT(3, f32, out_)
MF_PARAMS(ConvParams)

#elif MF_PART == 3
MF_SHARED(f32, tile_w, 1056) // [16 k][MF_TW]
MF_SHARED(f32, tile_x, 2304) // [16 k][MF_TX]

#elif MF_PART == 4
const int op = OP;
const bool transposed = op == 3;
const u32 taps = p.kh * p.kw;
if (op >= 2) {
    const u32 groups = p.c / p.cg;
    const u32 phases_h = transposed ? p.sh : 1u, phases_w = transposed ? p.sw : 1u;
    // The grid of one phase: every phase_h-th row and phase_w-th column of the output.
    const u32 grid_h = (p.ho + phases_h - 1u) / phases_h, grid_w = (p.wo + phases_w - 1u) / phases_w;
    const u32 oc_tiles = (p.og + 63u) / 64u, px_tiles = (grid_h * grid_w + u32(MF_CONV_PX) - 1u) / u32(MF_CONV_PX);
    const u32 tiles = px_tiles * oc_tiles * phases_h * phases_w * p.n * groups;
    const u32 step_y = transposed ? mf_phase_step(p.dh, p.sh) : 1u, step_x = transposed ? mf_phase_step(p.dw, p.sw) : 1u;
    // What this thread loads each step: input row xk (pixels LID % 16 + 16 j) and weight column wk
    // (channels LID / 16 + 16 r).
    const u32 xk = LID / 16u, wk = LID % 16u;
    for (u32 tile = WG; tile < tiles; tile += GROUPS) {
        u32 rest = tile;
        const u32 px0 = (rest % px_tiles) * u32(MF_CONV_PX);
        rest /= px_tiles;
        const u32 oc0 = (rest % oc_tiles) * 64u;
        rest /= oc_tiles;
        const u32 phase = rest % (phases_h * phases_w), ng = rest / (phases_h * phases_w);
        const u32 py = phase / phases_w, px = phase % phases_w;
        const u32 batch = ng / groups, g = ng % groups;
        // The taps of this phase: ky = ky0 + step_y · a for a < nky (all kh taps for a plain convolution).
        const u32 ky0 = transposed ? mf_phase_first(py, p.ph, p.dh, p.sh, p.kh, step_y) : 0u;
        const u32 kx0 = transposed ? mf_phase_first(px, p.pw, p.dw, p.sw, p.kw, step_x) : 0u;
        const u32 nky = ky0 < p.kh ? (p.kh - 1u - ky0) / step_y + 1u : 0u;
        const u32 nkx = kx0 < p.kw ? (p.kw - 1u - kx0) / step_x + 1u : 0u;
        const u32 k_all = p.cg * nky * nkx;
        // Where each of this thread's input pixels reads: ih = base_h + the tap's dy (likewise w); a pixel
        // outside the output reads nothing.
        int base_h[MF_CONV_J], base_w[MF_CONV_J];
        for (u32 j = 0u; j < u32(MF_CONV_J); ++j) {
            const u32 q = px0 + wk + 16u * j, gy = q / grid_w, gx = q % grid_w;
            const u32 oh = py + phases_h * gy, ow = px + phases_w * gx;
            const bool inside = q < grid_h * grid_w && oh < p.ho && ow < p.wo;
            base_h[j] = !inside ? -(1 << 30) : transposed ? int(gy) : int(oh * p.sh) - int(p.ph);
            base_w[j] = transposed ? int(gx) : int(ow * p.sw) - int(p.pw);
        }
        const u32 planes = p.x_off + (batch * p.c + g * p.cg) * p.h * p.w;
        // A weight's offset: row(oc) + ci · ci_stride + ky · kw + kx.
        const u32 ci_stride = transposed ? p.og * taps : taps;
        const u32 w_rows = p.w_off + (transposed ? g * p.cg * p.og * taps : g * p.og * p.cg * taps);
        const u32 w_row = transposed ? taps : p.cg * taps; // between the rows of two channels
        // (channel, a_y, a_x) of this thread's input row and weight column, advanced 16 each step: by d_ci,
        // d_ay, d_ax with carries.
        const u32 per_ci = max(nky * nkx, 1u), nkx1 = max(nkx, 1u), nky1 = max(nky, 1u);
        const u32 d_ax = 16u % nkx1, d_ay = (16u / nkx1) % nky1, d_ci = 16u / per_ci;
        u32 x_ci = xk / per_ci, x_ay = (xk % per_ci) / nkx1, x_ax = xk % nkx1;
        u32 w_ci = wk / per_ci, w_ay = (wk % per_ci) / nkx1, w_ax = wk % nkx1;
#define MF_CONV_ADVANCE(ci, ay, ax)              \
    {                                            \
        ax += d_ax;                              \
        const u32 mf_cx = ax >= nkx1 ? 1u : 0u;  \
        ax -= mf_cx * nkx1;                      \
        ay += d_ay + mf_cx;                      \
        const u32 mf_cy = ay >= nky1 ? 1u : 0u;  \
        ay -= mf_cy * nky1;                      \
        ci += d_ci + mf_cy;                      \
    }
        // The next step's values, k0 the step's first k, into registers xv and wv.
        f32 xv[MF_CONV_J], wv[4];
#define MF_CONV_LOAD(k0)                                                                                         \
    {                                                                                                            \
        const bool x_live = (k0) + xk < k_all, w_live = (k0) + wk < k_all;                                       \
        const u32 ky = ky0 + x_ay * step_y, kx = kx0 + x_ax * step_x;                                           \
        const int dy = transposed ? (int(py + p.ph) - int(ky * p.dh)) / int(p.sh) : int(ky * p.dh);             \
        const int dx = transposed ? (int(px + p.pw) - int(kx * p.dw)) / int(p.sw) : int(kx * p.dw);             \
        const u32 plane = planes + x_ci * p.h * p.w;                                                             \
        for (u32 j = 0u; j < u32(MF_CONV_J); ++j) {                                                              \
            const int ih = base_h[j] + dy, iw = base_w[j] + dx;                                                  \
            xv[j] = x_live && ih >= 0 && ih < int(p.h) && iw >= 0 && iw < int(p.w) ? x_[plane + u32(ih) * p.w + u32(iw)] \
                                                                                   : 0.0f;                       \
        }                                                                                                        \
        const u32 w_at = w_rows + w_ci * ci_stride + (ky0 + w_ay * step_y) * p.kw + kx0 + w_ax * step_x;        \
        for (u32 r = 0u; r < 4u; ++r) {                                                                          \
            const u32 oc = oc0 + xk + 16u * r;                                                                   \
            wv[r] = w_live && oc < p.og ? w_[w_at + oc * w_row] : 0.0f;                                          \
        }                                                                                                        \
    }
        MF_CONV_LOAD(0u)
#if defined(MF_SIMDGROUP_MATRIX)
        // SIMD-group s multiplies channels (s / 4) · 32 ... + 32 by pixels (s % 4) · 16 ... + 16 of the tile.
        const u32 sg_oc = (MF_SG_ID / 4u) * 32u, sg_px = (MF_SG_ID % 4u) * 16u;
        simdgroup_float8x8 acc[4][2];
        for (u32 i = 0u; i < 4u; ++i) {
            for (u32 j = 0u; j < 2u; ++j) {
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
#else
        const u32 tx = LID % 16u, ty = LID / 16u;
        f32 acc[4][8];
        for (u32 i = 0u; i < 4u; ++i) {
            for (u32 j = 0u; j < 8u; ++j) {
                acc[i][j] = 0.0f;
            }
        }
#endif
        for (u32 k0 = 0u; k0 < k_all; k0 += 16u) {
            for (u32 j = 0u; j < u32(MF_CONV_J); ++j) {
                tile_x[xk * u32(MF_TX) + wk + 16u * j] = xv[j];
            }
            for (u32 r = 0u; r < 4u; ++r) {
                tile_w[wk * u32(MF_TW) + xk + 16u * r] = wv[r];
            }
            BARRIER;
            if (k0 + 16u < k_all) { // in flight while the tile is multiplied
                MF_CONV_ADVANCE(x_ci, x_ay, x_ax)
                MF_CONV_ADVANCE(w_ci, w_ay, w_ax)
                MF_CONV_LOAD(k0 + 16u)
            }
#if defined(MF_SIMDGROUP_MATRIX)
            for (u32 kk = 0u; kk < 16u; kk += 8u) {
                simdgroup_float8x8 b[2];
                for (u32 j = 0u; j < 2u; ++j) { // [8 k][8 pixels]
                    simdgroup_load(b[j], &tile_x[kk * u32(MF_TX) + sg_px + 8u * j], ulong(MF_TX));
                }
                for (u32 i = 0u; i < 4u; ++i) { // [8 channels][8 k]: the weights tile read transposed
                    simdgroup_float8x8 a;
                    simdgroup_load(a, &tile_w[kk * u32(MF_TW) + sg_oc + 8u * i], ulong(MF_TW), ulong2(0, 0), true);
                    for (u32 j = 0u; j < 2u; ++j) {
                        simdgroup_multiply_accumulate(acc[i][j], a, b[j], acc[i][j]);
                    }
                }
            }
#else
            for (u32 kk = 0u; kk < 16u; ++kk) {
                f32 a[4], b[8];
                for (u32 i = 0u; i < 4u; ++i) {
                    a[i] = tile_w[kk * u32(MF_TW) + ty + 16u * i];
                }
                for (u32 j = 0u; j < 8u; ++j) {
                    b[j] = tile_x[kk * u32(MF_TX) + tx + 16u * j];
                }
                for (u32 i = 0u; i < 4u; ++i) {
                    for (u32 j = 0u; j < 8u; ++j) {
                        acc[i][j] += a[i] * b[j];
                    }
                }
            }
#endif
            BARRIER;
        }
        // Tile element (channel oc, tile pixel q) with its bias, into out unless it is past the edges.
#define MF_CONV_STORE(oc, q, value)                                                                \
    {                                                                                              \
        const u32 mf_q = (q), gy = mf_q / grid_w, gx = mf_q % grid_w;                              \
        const u32 oh = py + phases_h * gy, ow = px + phases_w * gx;                                \
        if ((oc) < p.og && mf_q < grid_h * grid_w && oh < p.ho && ow < p.wo) {                    \
            const u32 channel = g * p.og + (oc);                                                   \
            const f32 bias = p.has_b != 0u ? b_[p.b_off + channel] : 0.0f;                         \
            out_[((batch * p.o + channel) * p.ho + oh) * p.wo + ow] = (value) + bias;              \
        }                                                                                          \
    }
#if defined(MF_SIMDGROUP_MATRIX)
        // Each 8 × 8 block goes through this SIMD-group's 64 floats of tile_x, free after the last barrier.
        threadgroup f32* stage = &tile_x[MF_SG_ID * 64u];
        for (u32 i = 0u; i < 4u; ++i) {
            for (u32 j = 0u; j < 2u; ++j) {
                simdgroup_store(acc[i][j], stage, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (u32 e = MF_LANE; e < 64u; e += 32u) {
                    MF_CONV_STORE(oc0 + sg_oc + 8u * i + e / 8u, px0 + sg_px + 8u * j + e % 8u, stage[e])
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        BARRIER; // tile_x is the next tile's again
#else
        for (u32 i = 0u; i < 4u; ++i) {
            for (u32 j = 0u; j < 8u; ++j) {
                MF_CONV_STORE(oc0 + ty + 16u * i, px0 + tx + 16u * j, acc[i][j])
            }
        }
#endif
#undef MF_CONV_ADVANCE
#undef MF_CONV_LOAD
#undef MF_CONV_STORE
    }
}
for (u32 t = GID; op == 0 && t < p.count; t += NTHREADS) {
    const u32 runs = (p.wo + 3u) / 4u, ow0 = (t % runs) * 4u;
    const u32 rest = t / runs, oh = rest % p.ho, oc = (rest / p.ho) % p.o, batch = rest / (p.ho * p.o);
    const u32 g = oc / p.og;
    const f32 bias = p.has_b != 0u ? b_[p.b_off + oc] : 0.0f;
    f32 acc[4];
    for (u32 j = 0u; j < 4u; ++j) {
        acc[j] = bias;
    }
    for (u32 ci = 0u; ci < p.cg; ++ci) {
        const u32 plane = p.x_off + (batch * p.c + g * p.cg + ci) * p.h * p.w;
        const u32 wrow = p.w_off + (oc * p.cg + ci) * taps;
        for (u32 ky = 0u; ky < p.kh; ++ky) {
            const int ih = int(oh * p.sh + ky * p.dh) - int(p.ph);
            if (ih < 0 || ih >= int(p.h)) {
                continue;
            }
            const u32 row = plane + u32(ih) * p.w;
            for (u32 kx = 0u; kx < p.kw; ++kx) {
                const f32 weight = w_[wrow + ky * p.kw + kx];
                for (u32 j = 0u; j < 4u; ++j) {
                    const int iw = int((ow0 + j) * p.sw + kx * p.dw) - int(p.pw);
                    if (iw >= 0 && iw < int(p.w)) {
                        acc[j] += x_[row + u32(iw)] * weight;
                    }
                }
            }
        }
    }
    const u32 out_row = ((batch * p.o + oc) * p.ho + oh) * p.wo;
    for (u32 j = 0u; j < 4u && ow0 + j < p.wo; ++j) {
        out_[out_row + ow0 + j] = acc[j];
    }
}
#endif
