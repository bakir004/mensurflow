// out = condition ? x : y, the three broadcast to the contiguous out's shape. X_ID is x's and y's dtype.
#if MF_PART == 1

struct WhereParams {
    u32 n, rank, c_off, x_off, y_off;
    u32 shape[6], c_str[6], x_str[6], y_str[6];
};

#elif MF_PART == 2
MF_IN(0, u8, c_)
MF_IN(1, X_T, x_)
MF_IN(2, X_T, y_)
MF_OUT(3, X_T, out_)
MF_PARAMS(WhereParams)

#elif MF_PART == 4
for (u32 i = GID; i < p.n; i += NTHREADS) {
    u32 co = p.c_off, xo = p.x_off, yo = p.y_off, rest = i;
    for (int d = int(p.rank) - 1; d >= 0; --d) {
        const u32 size = p.shape[d];
        const u32 at = rest % size;
        rest /= size;
        co += at * p.c_str[d];
        xo += at * p.x_str[d];
        yo += at * p.y_str[d];
    }
    out_[i] = u32(c_[co]) != 0u ? x_[xo] : y_[yo];
}
#endif
