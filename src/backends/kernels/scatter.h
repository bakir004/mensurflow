// Writing into out along one axis by an index tensor (scatter, scatter_reduce, index_put, scatter_nd,
// masked_scatter, one_hot and the segment reductions). For each element of `shape` at index c: the target
// is out[o_off + sum of c[d] * o_str[d] + v * axis_stride] with v = indices[i_off + sum of c[d] * i_str[d]]
// (I_ID), checked as in gather.h; the value is src[s_off + sum of c[d] * s_str[d]] (fill 0), the constant
// `value` (fill 1), or the identity of OP's combination (fill 2, before a reduction that leaves x out).
// OP: 0 assign, 1 sum, 2 prod, 3 amax, 4 amin, combined as the CPU's cpu_scatter (amax and amin let NaN win).
//
// Assignments run in parallel: where indices repeat, one of the values lands (as in PyTorch). Combinations
// of 32-bit values (f32, i32) run in parallel with a compare-and-swap loop per target; 64-bit and bool ones
// need the caller to set serial, which runs everything in order on one thread (GPUs differ in 64-bit
// atomics), so the result is exactly the CPU's.
#if MF_PART == 1

struct ScatterParams {
    u32 n, rank, o_off, s_off, i_off, axis_stride, axis_size, wrap, check, fill, serial;
    f32 value;
    u32 shape[6], o_str[6], s_str[6], i_str[6];
};

MF_FN XC mf_scatter_combine(int op, XC a, XC b) {
    if (op == 1) {
        return a + b;
    }
    if (op == 2) {
        return a * b;
    }
    if (op == 3) {
        return ((b > a || b != b) && a == a) ? b : a;
    }
    if (op == 4) {
        return ((b < a || b != b) && a == a) ? b : a;
    }
    return b;
}

MF_FN XC mf_scatter_identity(int op) {
#if X_ID == 0
    return op == 2 ? 1.0f : op == 3 ? -INFINITY : op == 4 ? INFINITY : 0.0f;
#elif X_ID == 1
    return op == 2 ? 1 : op == 3 ? i32(u32(1) << 31) : op == 4 ? i32(~(u32(1) << 31)) : 0;
#elif X_ID == 2
    return op == 2 ? i64(1) : op == 3 ? i64(u64(1) << 63) : op == 4 ? i64(~(u64(1) << 63)) : i64(0);
#else
    return op == 2 || op == 4 ? 1u : 0u;
#endif
}

// A value as the bits of one 32-bit word, and back, for the compare-and-swap.
#if X_ID == 0
MF_FN u32 mf_to_word(f32 v) { return mf_float_bits(v); }
MF_FN f32 mf_from_word(u32 w) { return mf_bits_float(w); }
#elif X_ID == 1
MF_FN u32 mf_to_word(i32 v) { return u32(v); }
MF_FN i32 mf_from_word(u32 w) { return i32(w); }
#endif

#elif MF_PART == 2
MF_ATOMIC(0, X_T, out_)
MF_IN(1, X_T, src_)
MF_IN(2, I_T, i_)
MF_ATOMIC(3, u32, status_)
MF_PARAMS(ScatterParams)

#elif MF_PART == 4
const int op = OP;
const u32 first = p.serial != 0u ? 0u : GID;
const u32 step = p.serial != 0u ? 1u : NTHREADS;
if (p.serial == 0u || GID == 0u) {
    for (u32 e = first; e < p.n; e += step) {
        u32 oo = p.o_off, so = p.s_off, io = p.i_off, rest = e;
        for (int d = int(p.rank) - 1; d >= 0; --d) {
            const u32 at = rest % p.shape[d];
            rest /= p.shape[d];
            oo += at * p.o_str[d];
            so += at * p.s_str[d];
            io += at * p.i_str[d];
        }
        MF_INDEX v = MF_INDEX(i_[io]);
        const MF_INDEX size = MF_INDEX(p.axis_size);
        if (v < MF_INDEX(0) && p.wrap != 0u) {
            v += size;
        }
        if (v < MF_INDEX(0) || v >= size) {
            MF_CAS(status_, 0, 0u, p.check);
            continue;
        }
        const u32 target = oo + u32(v) * p.axis_stride;
        const XC value = p.fill == 0u ? XC(src_[so]) : p.fill == 1u ? XC(p.value) : mf_scatter_identity(op);
        if (op == 0 || p.fill != 0u) {
            out_[target] = X_T(value);
        } else if (p.serial != 0u) {
            out_[target] = X_T(mf_scatter_combine(op, XC(out_[target]), value));
        } else {
#if X_ID == 0 || X_ID == 1
            u32 seen = mf_to_word(XC(out_[target]));
            for (;;) {
                const u32 desired = mf_to_word(mf_scatter_combine(op, mf_from_word(seen), value));
                const u32 before = MF_CAS(out_, target, seen, desired);
                if (before == seen) {
                    break;
                }
                seen = before;
            }
#endif
        }
    }
}
#endif
