// Element offsets from rows of k indices (gather_nd, scatter_nd, index_put, one_hot): row r of the
// contiguous indices [rows, k] (I_ID) points at (r / per_batch) * batch_stride + sum of index[j] * strides[j],
// into out_ (i64). An index may be negative (from the end) when wrap is set; one outside its axis is
// reported to status_ as `check` (src/backends/gpu.cpp) and counted as 0.
#if MF_PART == 1

struct OffsetsParams {
    u32 rows, k, i_off, per_batch, batch_stride, wrap, check;
    u32 sizes[8], strides[8];
};

#elif MF_PART == 2
MF_IN(0, I_T, i_)
MF_OUT(1, i64, out_)
MF_ATOMIC(2, u32, status_)
MF_PARAMS(OffsetsParams)

#elif MF_PART == 4
for (u32 r = GID; r < p.rows; r += NTHREADS) {
    u32 offset = p.per_batch != 0u ? (r / p.per_batch) * p.batch_stride : 0u;
    for (u32 j = 0u; j < p.k; ++j) {
        MF_INDEX v = MF_INDEX(i_[p.i_off + r * p.k + j]);
        const MF_INDEX size = MF_INDEX(p.sizes[j]);
        if (v < MF_INDEX(0) && p.wrap != 0u) {
            v += size;
        }
        if (v < MF_INDEX(0) || v >= size) {
            MF_CAS(status_, 0, 0u, p.check);
            v = MF_INDEX(0);
        }
        offset += u32(v) * p.strides[j];
    }
    out_[r] = i64(offset);
}
#endif
