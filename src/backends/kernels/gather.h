// Reading x along one axis by an index tensor, into the contiguous out (gather, index_select, embedding,
// gather_nd, the index reads of the losses, upsampling and pooling). Output element i, at index c over
// `shape`, is x[x_off + sum of c[d] * x_str[d] + v * axis_stride] with v = indices[i_off + sum of
// c[d] * i_str[d]] (I_ID). So x_str has 0 where the index picks and i_str 0 where it is broadcast. An index
// may be negative (from the end of an axis of axis_size) when wrap is set; one outside it is reported to
// status_ as `check` and reads element 0.
#if MF_PART == 1

struct GatherParams {
    u32 n, rank, x_off, i_off, axis_stride, axis_size, wrap, check;
    u32 shape[6], x_str[6], i_str[6];
};

#elif MF_PART == 2
MF_IN(0, X_T, x_)
MF_IN(1, I_T, i_)
MF_OUT(2, X_T, out_)
MF_ATOMIC(3, u32, status_)
MF_PARAMS(GatherParams)

#elif MF_PART == 4
for (u32 i = GID; i < p.n; i += NTHREADS) {
    u32 xo = p.x_off, io = p.i_off, rest = i;
    for (int d = int(p.rank) - 1; d >= 0; --d) {
        const u32 at = rest % p.shape[d];
        rest /= p.shape[d];
        xo += at * p.x_str[d];
        io += at * p.i_str[d];
    }
    MF_INDEX v = MF_INDEX(i_[io]);
    const MF_INDEX size = MF_INDEX(p.axis_size);
    if (v < MF_INDEX(0) && p.wrap != 0u) {
        v += size;
    }
    if (v < MF_INDEX(0) || v >= size) {
        MF_CAS(status_, 0, 0u, p.check);
        v = MF_INDEX(0);
    }
    out_[i] = x_[xo + u32(v) * p.axis_stride];
}
#endif
