// Sorting lines with a bitonic network (sort, argsort, unique). Line `line` of the contiguous x
// [outer, size, inner] has its elements `inner` apart. Each line is copied into the work buffers keys_ and
// index_ padded to `padded` (a power of two) elements, sorted there by passes over (k, j), and copied out.
// The work indices are i32 (sizes are checked to fit): GPUs without 64-bit integer units (Apple's) would
// emulate every compare and move of an i64; only the store widens them.
//   OP 0 load:   keys_/index_ from x; index -1 marks padding
//   OP 1 step:   one (k, j) pass over all lines, a thread per compared pair
//   OP 2 chunks: every pass with k <= chunk inside shared memory, a workgroup per chunk of the work buffers
//   OP 3 merge:  the passes j = chunk / 2 ... 1 of one k > chunk, likewise
//   OP 4 store:  values_ and indices_ (i64) from the first `size` elements of each padded line
// The order is total, so the result is the CPU's stable sort exactly: padding last, then by value (NaN
// largest; descending reverses it), then by original index.
#if MF_PART == 1

struct SortParams {
    u32 lines, size, padded, inner, k, j, descending, chunk;
};

// a strictly before b, NaN largest.
MF_FN bool mf_less(XC a, XC b) { return a < b || (a == a && b != b); }

// Element (ka, ia) before (kb, ib) in the sorted line.
MF_FN bool mf_before(XC ka, i32 ia, XC kb, i32 ib, bool descending) {
    if (ia < 0 || ib < 0) {
        return ib < 0 && ia >= 0;
    }
    const bool lt = descending ? mf_less(kb, ka) : mf_less(ka, kb);
    const bool gt = descending ? mf_less(ka, kb) : mf_less(kb, ka);
    return lt || (!gt && ia < ib);
}

#elif MF_PART == 2
MF_IN(0, X_T, x_)
MF_OUT(1, X_T, keys_)
MF_OUT(2, i32, index_)
MF_OUT(3, X_T, values_)
MF_OUT(4, i64, indices_)
MF_PARAMS(SortParams)

#elif MF_PART == 3
MF_SHARED(XC, shared_keys, 2048)
MF_SHARED(i32, shared_index, 2048)

#elif MF_PART == 4
const int op = OP;
const bool descending = p.descending != 0u;
if (op == 0 || op == 4) {
    const u32 per_line = op == 0 ? p.padded : p.size;
    for (u32 t = GID; t < p.lines * per_line; t += NTHREADS) {
        const u32 line = t / per_line, j = t % per_line;
        const u32 at = (line / p.inner) * p.size * p.inner + line % p.inner + j * p.inner;
        if (op == 0) {
            keys_[t] = j < p.size ? x_[at] : X_T(0);
            index_[t] = j < p.size ? i32(j) : -1;
        } else {
            values_[at] = keys_[line * p.padded + j];
            indices_[at] = i64(index_[line * p.padded + j]);
        }
    }
} else if (op == 1) {
    const u32 pairs = p.padded / 2u;
    for (u32 q = GID; q < p.lines * pairs; q += NTHREADS) {
        const u32 line = q / pairs, r = q % pairs;
        const u32 i = ((r & ~(p.j - 1u)) << 1) | (r & (p.j - 1u)); // r with a 0 inserted at j's bit
        const u32 a = line * p.padded + i, b = a + p.j;
        const bool up = (i & p.k) == 0u;
        const XC ka = XC(keys_[a]), kb = XC(keys_[b]);
        const i32 ia = index_[a], ib = index_[b];
        if (up ? mf_before(kb, ib, ka, ia, descending) : mf_before(ka, ia, kb, ib, descending)) {
            keys_[a] = X_T(kb);
            keys_[b] = X_T(ka);
            index_[a] = ib;
            index_[b] = ia;
        }
    }
} else {
    const u32 chunks = p.lines * p.padded / p.chunk;
    for (u32 c = WG; c < chunks; c += GROUPS) {
        const u32 start = c * p.chunk;
        for (u32 t = LID; t < p.chunk; t += BLOCK) {
            shared_keys[t] = XC(keys_[start + t]);
            shared_index[t] = index_[start + t];
        }
        BARRIER;
        // op 2: k = 2, 4, ..., chunk with j = k/2 ... 1; op 3: the one k given, j = chunk/2 ... 1.
        for (u32 k = op == 2 ? 2u : p.k; k <= (op == 2 ? p.chunk : p.k); k *= 2u) {
            for (u32 j = op == 2 ? k / 2u : p.chunk / 2u; j > 0u; j /= 2u) {
                for (u32 r = LID; r < p.chunk / 2u; r += BLOCK) {
                    const u32 i = ((r & ~(j - 1u)) << 1) | (r & (j - 1u));
                    const bool up = ((start % p.padded + i) & k) == 0u;
                    const XC ka = shared_keys[i], kb = shared_keys[i + j];
                    const i32 ia = shared_index[i], ib = shared_index[i + j];
                    if (up ? mf_before(kb, ib, ka, ia, descending) : mf_before(ka, ia, kb, ib, descending)) {
                        shared_keys[i] = kb;
                        shared_keys[i + j] = ka;
                        shared_index[i] = ib;
                        shared_index[i + j] = ia;
                    }
                }
                BARRIER;
            }
        }
        for (u32 t = LID; t < p.chunk; t += BLOCK) {
            keys_[start + t] = X_T(shared_keys[t]);
            index_[start + t] = shared_index[t];
        }
        BARRIER;
    }
}
#endif
