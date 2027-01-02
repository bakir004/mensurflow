// Every elementwise op of src/ops/elementwise/table.def, and cast: out = op(x[, y]) over the shape they
// broadcast to. OP is the op's code (0 for cast). A variant is an (X_ID, O_ID) pair; it has the ops whose
// kinds take that pair: F ops f32 to f32, N ops a number type to itself, I ops an integer to itself, A ops
// any type to itself, P ops any type to bool, FP ops f32 to bool, cast any type to any other. Each thread
// takes outputs i, i + NTHREADS, ...: it walks i's index into the output's, x's and y's offsets, dividing
// by each dimension's size with its magic number (mf_divide). Most maps merge into one dimension (contiguous
// tensors, a scalar broadcast): those skip the walk.
#if MF_PART == 1

struct MapParams {
    u32 n, rank, o_off, x_off, y_off;
    f32 a, b;
    u32 shape[6], o_str[6], x_str[6], y_str[6];
    u32 magic[6], shift[6]; // dividing by shape[d] (mf_divide)
};

// cast: to bool nonzero; f32 to an integer truncated toward 0, NaN and out-of-range values giving the
// integer's minimum (as the CPU's cast and x86's cvttss2si); otherwise C's conversion.
MF_FN OC mf_convert(XC x) {
#if O_ID == 3
    return x != XC(0) ? OC(1) : OC(0);
#elif X_ID == 0 && O_ID == 1
    return (x >= -2147483648.0f && x < 2147483648.0f) ? i32(x) : i32(u32(1) << 31);
#elif X_ID == 0 && O_ID == 2
    return (x >= -9223372036854775808.0f && x < 9223372036854775808.0f) ? i64(x) : i64(u64(1) << 63);
#else
    return OC(x);
#endif
}

#define T XC
#if X_ID == 0 && O_ID == 0
#define MF_CASE_F(code, expression) case code: return OC(expression);
#else
#define MF_CASE_F(code, expression)
#endif
#if X_ID == O_ID && X_ID != 3
#define MF_CASE_N(code, expression) case code: return OC(expression);
#else
#define MF_CASE_N(code, expression)
#endif
#if X_ID == O_ID && (X_ID == 1 || X_ID == 2)
#define MF_CASE_I(code, expression) case code: return OC(expression);
#else
#define MF_CASE_I(code, expression)
#endif
#if X_ID == O_ID
#define MF_CASE_A(code, expression) case code: return OC(expression);
#else
#define MF_CASE_A(code, expression)
#endif
#if O_ID == 3
#define MF_CASE_P(code, expression) case code: return OC(expression);
#else
#define MF_CASE_P(code, expression)
#endif
#if X_ID == 0 && O_ID == 3
#define MF_CASE_FP(code, expression) case code: return OC(expression);
#else
#define MF_CASE_FP(code, expression)
#endif
#define MF_UNARY(code, name, kind, expression) MF_CASE_##kind(code, expression)
#define MF_BINARY(code, name, kind, expression) MF_CASE_##kind(code, expression)

MF_FN OC mf_apply(int op, XC x, XC y, float a, float b) {
    switch (op) {
    case 0:
        return mf_convert(x);
#include "ops/elementwise/table.def"
    }
    return OC(0);
}
#undef T

#elif MF_PART == 2
MF_IN(0, X_T, x_)
MF_IN(1, X_T, y_)
MF_OUT(2, O_T, out_)
MF_PARAMS(MapParams)

#elif MF_PART == 4
if (p.rank == 1u) {
    const u32 os = p.o_str[0], xs = p.x_str[0], ys = p.y_str[0];
    for (u32 i = GID; i < p.n; i += NTHREADS) {
        out_[p.o_off + i * os] = O_T(mf_apply(OP, XC(x_[p.x_off + i * xs]), XC(y_[p.y_off + i * ys]), p.a, p.b));
    }
    return;
}
for (u32 i = GID; i < p.n; i += NTHREADS) {
    u32 oo = p.o_off, xo = p.x_off, yo = p.y_off, rest = i;
    for (int d = int(p.rank) - 1; d >= 0; --d) {
        const u32 next = mf_divide(rest, p.magic[d], p.shift[d]);
        const u32 at = rest - next * p.shape[d];
        rest = next;
        oo += at * p.o_str[d];
        xo += at * p.x_str[d];
        yo += at * p.y_str[d];
    }
    out_[oo] = O_T(mf_apply(OP, XC(x_[xo]), XC(y_[yo]), p.a, p.b));
}
#endif
