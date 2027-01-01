// out = A + alpha·x·yᵀ, one pass over A: out (contiguous, m × n) element (i, j) is a[a_off + i·a_row +
// j·a_col] + alpha·x[x_off + i·x_str]·y[y_off + j·y_str]. Each thread takes elements e, e + NTHREADS, ... f32.
#if MF_PART == 1

struct GerParams {
    u32 m, n, a_off, a_row, a_col, x_off, x_str, y_off, y_str;
    f32 alpha;
};

#elif MF_PART == 2
MF_IN(0, f32, a_)
MF_IN(1, f32, x_)
MF_IN(2, f32, y_)
MF_OUT(3, f32, out_)
MF_PARAMS(GerParams)

#elif MF_PART == 3

#elif MF_PART == 4
const u32 total = p.m * p.n;
for (u32 e = GID; e < total; e += NTHREADS) {
    const u32 i = e / p.n, j = e % p.n;
    out_[e] = a_[p.a_off + i * p.a_row + j * p.a_col] + p.alpha * x_[p.x_off + i * p.x_str] * y_[p.y_off + j * p.y_str];
}
#endif
