// Reductions over one strided run per output (ReduceOp, src/ops/reduction/reduction.hpp): OP 0 sum, 1 prod,
// 2 max, 3 min, 4 sum of squares, 5 any, 6 all, 7 argmax, 8 argmin, 9 sum of |x|. X_ID is x's dtype, O_ID the result's:
// x's for max and min, bool for any and all, i64 for the arg ops and integer sums and products. Values are
// combined in f32 for f32 and in i64 otherwise; NaN wins in max, min and the arg ops, and an arg op's ties
// go to the first index, as on the CPU.
//
// Output o reduces the n elements `stride` apart from x_off + sum of index[d] * x_str[d] over its kept
// index. Either mode can cut each run into groups_per_out pieces of per_group elements, written to
// consecutive outputs (o · groups_per_out + piece), which the caller reduces again (not for the arg ops).
// Mode 0: one thread per output or piece, the threads of a piece side by side over consecutive outputs:
// for runs down columns (a sum over rows), neighbouring threads read neighbouring elements, so every read
// is coalesced. Mode 1: one workgroup per output or piece, its threads side by side along the run. A workgroup folds its threads' values by subgroup
// shuffles for f32 (MF_WORKGROUP_FOLD), and by a tree in shared memory for the integers (which GLSL cannot
// shuffle as 64-bit) and the arg ops (value and index pairs). Sums of f32 are multiplied by scale (mean).
#if MF_PART == 1

struct ReduceParams {
    u32 outputs, rank, x_off, n, stride, per_group, groups_per_out, mode;
    f32 scale;
    u32 shape[6], x_str[6];
};

#if X_ID == 0
#define ACC f32
MF_FN bool mf_is_nan(ACC v) { return isnan(v); }
MF_FN ACC mf_lowest() { return -INFINITY; }
MF_FN ACC mf_highest() { return INFINITY; }
#else
#define ACC i64
MF_FN bool mf_is_nan(ACC v) { return false; }
MF_FN ACC mf_lowest() { return i64(u64(1) << 63); }
MF_FN ACC mf_highest() { return i64(~(u64(1) << 63)); }
#endif

#define MF_NONE 0xffffffffu

MF_FN ACC mf_identity(int op) {
    return (op == 1 || op == 6) ? ACC(1) : op == 2 ? mf_lowest() : op == 3 ? mf_highest() : ACC(0);
}

// A value as the op adds it up: squared for sum of squares, |v| for sum of |x|, 0 or 1 for any and all.
MF_FN ACC mf_prepare(int op, ACC v) {
    return op == 4 ? v * v : op == 9 ? (v < ACC(0) ? -v : v) : (op == 5 || op == 6) ? (v != ACC(0) ? ACC(1) : ACC(0)) : v;
}

MF_FN ACC mf_combine(int op, ACC a, ACC b) {
    if (op == 1) {
        return a * b;
    }
    if (op == 2 || op == 5) { // any: the largest of 0s and 1s
        return mf_is_nan(a) ? a : (mf_is_nan(b) || b > a) ? b : a;
    }
    if (op == 3 || op == 6) {
        return mf_is_nan(a) ? a : (mf_is_nan(b) || b < a) ? b : a;
    }
    return a + b;
}

// Whether (b, bi) beats (a, ai) for argmax (op 7) or argmin: NaN first, then the larger (smaller) value,
// then the smaller index. MF_NONE marks no element yet.
MF_FN bool mf_beats(int op, ACC a, u32 ai, ACC b, u32 bi) {
    if (bi == MF_NONE) {
        return false;
    }
    if (ai == MF_NONE) {
        return true;
    }
    const bool an = mf_is_nan(a), bn = mf_is_nan(b);
    if (an != bn) {
        return bn;
    }
    if (!an && b != a) {
        return op == 7 ? b > a : b < a;
    }
    return bi < ai;
}

#elif MF_PART == 2
MF_IN(0, X_T, x_)
MF_OUT(1, O_T, out_)
MF_PARAMS(ReduceParams)

#elif MF_PART == 3
MF_SHARED(ACC, partial, 1024)
MF_SHARED(u32, partial_index, 1024)

#elif MF_PART == 4
const int op = OP;
const bool arg = op == 7 || op == 8;
if (p.mode == 0u) { // one thread per output (or piece of one)
    for (u32 g = GID; g < p.outputs * p.groups_per_out; g += NTHREADS) {
        const u32 o = g % p.outputs, piece = g / p.outputs;
        u32 at;
        MF_OFFSET(at, p.x_off, o, p.rank, p.shape, p.x_str)
        ACC acc = mf_identity(op);
        u32 best = MF_NONE;
        const u32 last = min(p.n, (piece + 1u) * p.per_group);
        for (u32 j = piece * p.per_group; j < last; ++j) { // x_[at + j * stride], not a running offset: see gemv.h
            const ACC v = ACC(XC(x_[at + j * p.stride]));
            if (arg) {
                if (mf_beats(op, acc, best, v, j)) {
                    acc = v;
                    best = j;
                }
            } else {
                acc = mf_combine(op, acc, mf_prepare(op, v));
            }
        }
#if X_ID == 0 && O_ID == 0
        acc = acc * p.scale;
#endif
        out_[o * p.groups_per_out + piece] = arg ? O_T(best) : O_T(OC(acc));
    }
} else {
    const u32 total = p.outputs * p.groups_per_out;
    for (u32 g = WG; g < total; g += GROUPS) { // one workgroup per output (or piece of one)
        const u32 o = g / p.groups_per_out, piece = g % p.groups_per_out;
        u32 base;
        MF_OFFSET(base, p.x_off, o, p.rank, p.shape, p.x_str)
        const u32 first = piece * p.per_group;
        const u32 last = min(p.n, first + p.per_group);
        ACC acc = mf_identity(op);
        u32 best = MF_NONE;
        for (u32 j = first + LID; j < last; j += BLOCK) {
            const ACC v = ACC(XC(x_[base + j * p.stride]));
            if (arg) {
                if (mf_beats(op, acc, best, v, j)) {
                    acc = v;
                    best = j;
                }
            } else {
                acc = mf_combine(op, acc, mf_prepare(op, v));
            }
        }
#if X_ID == 0
        if (!arg) {
#define MF_REDUCE_COMBINE(a, b) mf_combine(op, a, b)
            ACC r;
            MF_WORKGROUP_FOLD(ACC, r, acc, MF_REDUCE_COMBINE, partial)
#undef MF_REDUCE_COMBINE
            if (LID == 0u) {
#if O_ID == 0
                r = r * p.scale;
#endif
                out_[g] = O_T(OC(r));
            }
            continue;
        }
#endif
        partial[LID] = acc;
        partial_index[LID] = best;
        BARRIER;
        for (u32 s = BLOCK / 2u; s > 0u; s /= 2u) {
            if (LID < s) {
                if (arg) {
                    if (mf_beats(op, partial[LID], partial_index[LID], partial[LID + s], partial_index[LID + s])) {
                        partial[LID] = partial[LID + s];
                        partial_index[LID] = partial_index[LID + s];
                    }
                } else {
                    partial[LID] = mf_combine(op, partial[LID], partial[LID + s]);
                }
            }
            BARRIER;
        }
        if (LID == 0u) {
            ACC r = partial[0];
#if X_ID == 0 && O_ID == 0
            r = r * p.scale;
#endif
            out_[g] = arg ? O_T(partial_index[0]) : O_T(OC(r));
        }
        BARRIER;
    }
}
#endif
