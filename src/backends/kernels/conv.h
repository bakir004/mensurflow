// 2-d convolution on the GPU (conv2d, and conv1d and the transposed convolutions through it), x [N, C, H, W]
// and weight [O, C / groups, kh, kw] contiguous at x_off and w_off. Padding is read as zeros by a bounds
// check, so it needs no copy. f32.
//   OP 0 direct: out [N, O, Ho, Wo] contiguous, a thread per output element summing its cg·kh·kw taps, plus
//        bias[o] if has_b; for few taps per output (depthwise), where a gemm would have nothing to reuse.
//   OP 1 patches: out [N·groups, cg·kh·kw, Ho·Wo] contiguous, the input under every tap of every output pixel
//        (im2col), so that batch (n, g) of weight [groups, og, K] times it is the output [N, O, Ho, Wo].
//   OP 2 implicit gemm: out [N, O, Ho, Wo] as OP 0, as the gemm W[g] [og, K] · patches, but with the patch
//        matrix never written: a workgroup (256 threads) computes a 64-channel × 128-pixel tile, loading
//        16-deep slices of the weights and of the input under the taps into shared memory; each thread adds
//        up 4 × 8 outputs in registers, 12 reads of shared memory for 32 multiply-adds. `count` is then the
//        number of tiles.
#if MF_PART == 1

struct ConvParams {
    u32 n, c, h, w, o, ho, wo, kh, kw, sh, sw, ph, pw, dh, dw, cg, og, x_off, w_off, b_off, has_b, count;
};

#elif MF_PART == 2
MF_IN(0, f32, x_)
MF_IN(1, f32, w_)
MF_IN(2, f32, b_)
MF_OUT(3, f32, out_)
MF_PARAMS(ConvParams)

#elif MF_PART == 3
MF_SHARED(f32, tile_w, 1024) // [16 k][64 channels]
MF_SHARED(f32, tile_x, 2048) // [16 k][128 pixels]

#elif MF_PART == 4
// x at tap (ky, kx) of output pixel (oh, ow) in the plane starting at `plane`, 0 in the padding (a macro:
// GLSL functions cannot take a buffer).
#define MF_CONV_TAP(result, plane, oh, ow, ky, kx)                                                      \
    {                                                                                                   \
        const int ih = int((oh) * p.sh + (ky) * p.dh) - int(p.ph), iw = int((ow) * p.sw + (kx) * p.dw) - int(p.pw); \
        result = ih < 0 || ih >= int(p.h) || iw < 0 || iw >= int(p.w) ? 0.0f : x_[(plane) + u32(ih) * p.w + u32(iw)]; \
    }
const int op = OP;
const u32 pixels = p.ho * p.wo, taps = p.kh * p.kw;
if (op == 2) {
    const u32 k_all = p.cg * taps, groups = p.c / p.cg;
    const u32 oc_tiles = (p.og + 63u) / 64u, px_tiles = (pixels + 127u) / 128u;
    const u32 tx = LID % 16u, ty = LID / 16u;
    // The input element this thread loads at every step: pixel LID % 128 of the tile, k rows LID / 128 + 2r.
    const u32 load_px = LID % 128u, load_k = LID / 128u;
    for (u32 tile = WG; tile < p.count; tile += GROUPS) {
        const u32 px0 = (tile % px_tiles) * 128u, rest = tile / px_tiles;
        const u32 oc0 = (rest % oc_tiles) * 64u, ng = rest / oc_tiles;
        const u32 batch = ng / groups, g = ng % groups;
        const u32 my_pixel = px0 + load_px, my_oh = my_pixel / p.wo, my_ow = my_pixel % p.wo;
        const u32 planes = p.x_off + (batch * p.c + g * p.cg) * p.h * p.w;
        f32 acc[4][8];
        for (u32 i = 0u; i < 4u; ++i) {
            for (u32 j = 0u; j < 8u; ++j) {
                acc[i][j] = 0.0f;
            }
        }
        for (u32 k0 = 0u; k0 < k_all; k0 += 16u) {
            for (u32 r = 0u; r < 4u; ++r) { // weights [16 k][64 channels]: adjacent threads read adjacent k
                const u32 wk = LID % 16u, woc = LID / 16u + 16u * r;
                tile_w[wk * 64u + woc] = k0 + wk < k_all && oc0 + woc < p.og
                                             ? w_[p.w_off + (g * p.og + oc0 + woc) * k_all + k0 + wk] : 0.0f;
            }
            for (u32 r = 0u; r < 8u; ++r) { // input [16 k][128 pixels]: adjacent threads read adjacent pixels
                const u32 xk = load_k + 2u * r, k = k0 + xk;
                f32 v = 0.0f;
                if (k < k_all && my_pixel < pixels) {
                    const u32 ci = k / taps, ky = (k % taps) / p.kw, kx = k % p.kw;
                    MF_CONV_TAP(v, planes + ci * p.h * p.w, my_oh, my_ow, ky, kx)
                }
                tile_x[xk * 128u + load_px] = v;
            }
            BARRIER;
            for (u32 kk = 0u; kk < 16u; ++kk) {
                f32 a[4], b[8];
                for (u32 i = 0u; i < 4u; ++i) {
                    a[i] = tile_w[kk * 64u + ty + 16u * i];
                }
                for (u32 j = 0u; j < 8u; ++j) {
                    b[j] = tile_x[kk * 128u + tx + 16u * j];
                }
                for (u32 i = 0u; i < 4u; ++i) {
                    for (u32 j = 0u; j < 8u; ++j) {
                        acc[i][j] += a[i] * b[j];
                    }
                }
            }
            BARRIER;
        }
        for (u32 i = 0u; i < 4u; ++i) {
            const u32 oc = oc0 + ty + 16u * i;
            if (oc >= p.og) {
                continue;
            }
            const u32 channel = g * p.og + oc;
            const f32 bias = p.has_b != 0u ? b_[p.b_off + channel] : 0.0f;
            for (u32 j = 0u; j < 8u; ++j) {
                const u32 pixel = px0 + tx + 16u * j;
                if (pixel < pixels) {
                    out_[(batch * p.o + channel) * pixels + pixel] = acc[i][j] + bias;
                }
            }
        }
    }
}
for (u32 t = GID; op != 2 && t < p.count; t += NTHREADS) {
    const u32 pixel = t % pixels, oh = pixel / p.wo, ow = pixel % p.wo;
    if (op == 0) {
        const u32 rest = t / pixels, oc = rest % p.o, batch = rest / p.o;
        const u32 g = oc / p.og;
        f32 acc = p.has_b != 0u ? b_[p.b_off + oc] : 0.0f;
        for (u32 ci = 0u; ci < p.cg; ++ci) {
            const u32 plane = p.x_off + (batch * p.c + g * p.cg + ci) * p.h * p.w;
            const u32 wrow = p.w_off + (oc * p.cg + ci) * taps;
            for (u32 ky = 0u; ky < p.kh; ++ky) {
                for (u32 kx = 0u; kx < p.kw; ++kx) {
                    f32 v;
                    MF_CONV_TAP(v, plane, oh, ow, ky, kx)
                    acc += v * w_[wrow + ky * p.kw + kx];
                }
            }
        }
        out_[t] = acc;
    } else {
        const u32 k = (t / pixels) % (p.cg * taps), ng = t / (pixels * p.cg * taps);
        const u32 ci = k / taps, ky = (k % taps) / p.kw, kx = k % p.kw;
        const u32 groups = p.c / p.cg, batch = ng / groups, g = ng % groups;
        f32 v;
        MF_CONV_TAP(v, p.x_off + (batch * p.c + g * p.cg + ci) * p.h * p.w, oh, ow, ky, kx)
        out_[t] = v;
    }
}
#undef MF_CONV_TAP
#endif
