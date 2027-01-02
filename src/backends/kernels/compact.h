// Keeping the elements a mask selects, in order (masked_select, nonzero, unique). The contiguous mask_
// [n] and position_ [n] (the running count of the mask, i32 or i64 by I_ID: element i's place is
// position_[i] - 1) say where each kept element goes. OP 0: out[place] = x[i]; 1: out[place] = i; 2: out[place * rank + d] =
// index d of i over `shape` (nonzero). X_ID is x's and out's dtype (i64 for 1 and 2).
#if MF_PART == 1

struct CompactParams {
    u32 n, rank;
    u32 shape[6];
};

#elif MF_PART == 2
MF_IN(0, u8, mask_)
MF_IN(1, I_T, position_)
MF_IN(2, X_T, x_)
MF_OUT(3, X_T, out_)
MF_PARAMS(CompactParams)

#elif MF_PART == 4
const int op = OP;
for (u32 i = GID; i < p.n; i += NTHREADS) {
    if (u32(mask_[i]) == 0u) {
        continue;
    }
    const u32 place = u32(position_[i]) - 1u;
    if (op == 0) {
        out_[place] = x_[i];
    } else if (op == 1) {
        out_[place] = X_T(i);
    } else {
        u32 rest = i;
        for (int d = int(p.rank) - 1; d >= 0; --d) {
            out_[place * p.rank + u32(d)] = X_T(rest % p.shape[d]);
            rest /= p.shape[d];
        }
    }
}
#endif
