// Sums of contiguous row ranges (segment_sum with sorted ids): out[s, c] = the sum of data[j, c] for j in
// [bounds[s], bounds[s + 1]), data the contiguous [N, D] at data_off, bounds i64 [segments + 1]. A workgroup
// per segment adds its rows in shared memory, where an atomic add per row would serialize: sorted ids send
// every thread of a workgroup to the same element. OP 0: D small, the workgroup folds one column at a time;
// OP 1: D large, a thread per column walks the rows. f32.
#if MF_PART == 1

struct SegmentsParams {
    u32 segments, d, data_off;
};

#elif MF_PART == 2
MF_IN(0, f32, data_)
MF_IN(1, i64, bounds_)
MF_OUT(2, f32, out_)
MF_PARAMS(SegmentsParams)

#elif MF_PART == 3
MF_SHARED(f32, folded, 1024)

#elif MF_PART == 4
const int op = OP;
for (u32 s = WG; s < p.segments; s += GROUPS) {
    const u32 first = u32(bounds_[s]), last = u32(bounds_[s + 1u]);
    if (op == 1) {
        for (u32 c = LID; c < p.d; c += BLOCK) {
            f32 acc = 0.0f;
            for (u32 j = first; j < last; ++j) {
                acc += data_[p.data_off + j * p.d + c];
            }
            out_[s * p.d + c] = acc;
        }
    } else {
        for (u32 c = 0u; c < p.d; ++c) {
            f32 mine = 0.0f;
            for (u32 j = first + LID; j < last; j += BLOCK) {
                mine += data_[p.data_off + j * p.d + c];
            }
            folded[LID] = mine;
            BARRIER;
            for (u32 count = BLOCK; count > 1u;) {
                const u32 lower = (count + 1u) / 2u;
                if (LID < count - lower) {
                    folded[LID] = folded[LID] + folded[LID + lower];
                }
                BARRIER;
                count = lower;
            }
            if (LID == 0u) {
                out_[s * p.d + c] = folded[0];
            }
            BARRIER;
        }
    }
}
#endif
