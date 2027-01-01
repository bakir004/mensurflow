// 2-d pooling and resizing of the contiguous x [planes = N·C, H, W] at x_off into the contiguous out
// [planes, Ho, Wo], a thread per output. Pooling windows are kh × kw at stride (sh, sw) over x padded by
// (ph, pw); the padding is skipped by a bounds check, so it needs no copy. f32.
//   OP 0 max (NaN if the window has one); OP 1 average, over kh·kw if include_pad, else over the taps inside
//   x; OP 2 max and, into idx_, the position ih·W + iw of the first maximum (the first NaN if any);
//   OP 3 nearest resize: source (i·H) / Ho; OP 4 bilinear resize, align_corners if include_pad is 1
//   (the source coordinate as in upsample_bilinear2d: clamped to [0, H - 1]).
#if MF_PART == 1

struct PoolParams {
    u32 planes, h, w, ho, wo, kh, kw, sh, sw, ph, pw, x_off, include_pad, count;
};

// The source coordinate of output i when resizing n to size, and its weight toward the next one.
MF_FN f32 mf_linear_source(u32 i, u32 n, u32 size, u32 align_corners) {
    f32 s = align_corners != 0u ? (size > 1u ? f32(i) * f32(n - 1u) / f32(size - 1u) : 0.0f)
                                : max(0.0f, (f32(i) + 0.5f) * f32(n) / f32(size) - 0.5f);
    return min(s, f32(n - 1u));
}

#elif MF_PART == 2
MF_IN(0, f32, x_)
MF_OUT(1, f32, out_)
MF_OUT(2, i64, idx_)
MF_PARAMS(PoolParams)

#elif MF_PART == 4
const int op = OP;
for (u32 t = GID; t < p.count; t += NTHREADS) {
    const u32 ow = t % p.wo, oh = (t / p.wo) % p.ho, plane = t / (p.wo * p.ho);
    const u32 base = p.x_off + plane * p.h * p.w;
    if (op == 3) {
        const u32 ih = min(p.h - 1u, (oh * p.h) / p.ho), iw = min(p.w - 1u, (ow * p.w) / p.wo);
        out_[t] = x_[base + ih * p.w + iw];
        continue;
    }
    if (op == 4) {
        const f32 sy = mf_linear_source(oh, p.h, p.ho, p.include_pad), sx = mf_linear_source(ow, p.w, p.wo, p.include_pad);
        const u32 y0 = u32(floor(sy)), x0 = u32(floor(sx));
        const u32 y1 = min(p.h - 1u, y0 + 1u), x1 = min(p.w - 1u, x0 + 1u);
        const f32 ly = sy - f32(y0), lx = sx - f32(x0);
        const f32 a = x_[base + y0 * p.w + x0], b = x_[base + y0 * p.w + x1];
        const f32 c = x_[base + y1 * p.w + x0], d = x_[base + y1 * p.w + x1];
        const f32 top = a + (b - a) * lx, bottom = c + (d - c) * lx;
        out_[t] = top + (bottom - top) * ly;
        continue;
    }
    f32 best = op == 1 ? 0.0f : -INFINITY;
    int at = -1;
    u32 inside = 0u;
    for (u32 ky = 0u; ky < p.kh; ++ky) {
        const int ih = int(oh * p.sh + ky) - int(p.ph);
        if (ih < 0 || ih >= int(p.h)) {
            continue;
        }
        for (u32 kx = 0u; kx < p.kw; ++kx) {
            const int iw = int(ow * p.sw + kx) - int(p.pw);
            if (iw < 0 || iw >= int(p.w)) {
                continue;
            }
            const int position = ih * int(p.w) + iw;
            const f32 v = x_[base + u32(position)];
            if (op == 1) {
                best += v;
                ++inside;
            } else if (at < 0 || v > best || (isnan(v) && !isnan(best))) {
                best = v;
                at = position;
            }
        }
    }
    if (op == 1) {
        best = best / f32(p.include_pad != 0u ? p.kh * p.kw : inside);
    }
    out_[t] = best;
    if (op == 2) {
        idx_[t] = i64(at);
    }
}
#endif
