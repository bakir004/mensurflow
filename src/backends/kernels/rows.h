// Ops over each row of a contiguous x ([rows, n], row r at x_off + r·n) in one kernel: a workgroup per row
// folds the row's statistics in shared memory, then writes the row, so x is read two or three times (the
// rows stay in the caches between the passes) and written once, where the same op as map and reduce
// launches writes and rereads every intermediate. OP 0 softmax, 1 log_softmax, 2 layer norm (group and
// instance norm too), 3 RMS norm, 4 variance and 5 standard deviation of each row into out[r] (eps is then
// the scale 1 / (n - correction)). With causal, softmax sees element j of row r only if j <= r % causal_l +
// causal_shift (attention's causal mask: a query sees the keys up to its own); the others read as -inf. Softmax subtracts the row's max, or 0 where it is not finite, as
// finite_max does on the CPU. The norms then apply w[c] and b[c] if has_w and has_b, c = (r % w_groups) ·
// w_per + j / w_inner for element j (layer norm: j; group norm: the channel). f32.
#if MF_PART == 1

struct RowsParams {
    u32 rows, n, x_off, has_w, has_b, w_off, b_off, w_groups, w_per, w_inner;
    f32 eps;
    u32 causal, causal_l;
    int causal_shift;
};

#elif MF_PART == 2
MF_IN(0, f32, x_)
MF_IN(1, f32, w_)
MF_IN(2, f32, b_)
MF_OUT(3, f32, out_)
MF_PARAMS(RowsParams)

#elif MF_PART == 3
MF_SHARED(f32, folded, 1024)

#elif MF_PART == 4
// The row's value of `expression` (in terms of v = the element) folded with `combine` into `result`, the same
// in every thread of the workgroup.
#define MF_ROW_FOLD(result, identity, expression, combine)                \
    {                                                                     \
        f32 mine = identity;                                              \
        for (u32 j = LID; j < p.n; j += BLOCK) {                          \
            const f32 v = int(j) <= limit ? x_[base + j] : -INFINITY;     \
            mine = combine(mine, (expression));                           \
        }                                                                 \
        folded[LID] = mine;                                               \
        BARRIER;                                                          \
        for (u32 count = BLOCK; count > 1u;) {                            \
            const u32 lower = (count + 1u) / 2u;                          \
            if (LID < count - lower) {                                    \
                folded[LID] = combine(folded[LID], folded[LID + lower]);  \
            }                                                             \
            BARRIER;                                                      \
            count = lower;                                                \
        }                                                                 \
        result = folded[0];                                               \
        BARRIER;                                                          \
    }
#define MF_ADD(a, b) ((a) + (b))
#define MF_MAX(a, b) mf_maximum(a, b)
const int op = OP;
for (u32 r = WG; r < p.rows; r += GROUPS) {
    const u32 base = p.x_off + r * p.n, out_base = r * p.n;
    const int limit = p.causal != 0u ? int(r % p.causal_l) + p.causal_shift : int(p.n);
    if (op >= 4) {
        f32 total;
        MF_ROW_FOLD(total, 0.0f, v, MF_ADD)
        const f32 mean = total / f32(p.n);
        f32 squares;
        MF_ROW_FOLD(squares, 0.0f, (v - mean) * (v - mean), MF_ADD)
        if (LID == 0u) {
            out_[r] = op == 4 ? squares * p.eps : sqrt(squares * p.eps);
        }
    } else if (op <= 1) {
        f32 m;
        MF_ROW_FOLD(m, -INFINITY, v, MF_MAX)
        m = isinf(m) || isnan(m) ? 0.0f : m;
        f32 s;
        MF_ROW_FOLD(s, 0.0f, mf_exp(v - m), MF_ADD)
        const f32 log_s = mf_log(s);
        for (u32 j = LID; j < p.n; j += BLOCK) {
            const f32 v = (int(j) <= limit ? x_[base + j] : -INFINITY) - m;
            out_[out_base + j] = op == 0 ? mf_exp(v) / s : v - log_s;
        }
    } else {
        f32 mean = 0.0f;
        f32 scale;
        if (op == 2) {
            f32 total;
            MF_ROW_FOLD(total, 0.0f, v, MF_ADD)
            mean = total / f32(p.n);
            f32 squares;
            MF_ROW_FOLD(squares, 0.0f, (v - mean) * (v - mean), MF_ADD)
            scale = 1.0f / sqrt(squares / f32(p.n) + p.eps);
        } else {
            f32 squares;
            MF_ROW_FOLD(squares, 0.0f, v * v, MF_ADD)
            scale = 1.0f / sqrt(squares / f32(p.n) + p.eps);
        }
        for (u32 j = LID; j < p.n; j += BLOCK) {
            const u32 c = (r % p.w_groups) * p.w_per + j / p.w_inner;
            f32 y = (x_[base + j] - mean) * scale;
            if (p.has_w != 0u) {
                y = y * w_[p.w_off + c];
            }
            if (p.has_b != 0u) {
                y = y + b_[p.b_off + c];
            }
            out_[out_base + j] = y;
        }
    }
}
#undef MF_ROW_FOLD
#undef MF_ADD
#undef MF_MAX
#endif
