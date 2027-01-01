// out = alpha·op(A)·x + beta·y for an m × n op(A), whose element (i, j) is a[a_off + i·a_row + j·a_col] (a
// transposed A swaps the two strides); x[x_off + j·x_str], y[y_off + i·y_str], has_y 0 for no y. f32.
// Mode 0, for rows of op(A) contiguous: a workgroup per output, its threads walking the row `items` at a time
// and folding their sums in shared memory. Mode 1, for columns contiguous (a transposed A): 32 outputs per
// workgroup (BLOCK a multiple of 32), a thread for each part of each
// output, its column walked by BLOCK / 32 threads; neighbouring threads read neighbouring addresses of a row.
#if MF_PART == 1

struct GemvParams {
    u32 m, n, a_off, a_row, a_col, x_off, x_str, y_off, y_str, has_y, mode;
    f32 alpha, beta;
};

#elif MF_PART == 2
MF_IN(0, f32, a_)
MF_IN(1, f32, x_)
MF_IN(2, f32, y_)
MF_OUT(3, f32, out_)
MF_PARAMS(GemvParams)

#elif MF_PART == 3
MF_SHARED(f32, sums, 1024)

#elif MF_PART == 4
if (p.mode == 0u) {
    for (u32 i = WG; i < p.m; i += GROUPS) {
        const u32 row = p.a_off + i * p.a_row;
        f32 sum = 0.0f;
        for (u32 j = LID; j < p.n; j += BLOCK) {
            sum += a_[row + j * p.a_col] * x_[p.x_off + j * p.x_str];
        }
        sums[LID] = sum;
        BARRIER;
        for (u32 count = BLOCK; count > 1u;) {
            const u32 lower = (count + 1u) / 2u;
            if (LID < count - lower) {
                sums[LID] += sums[LID + lower];
            }
            BARRIER;
            count = lower;
        }
        if (LID == 0u) {
            const f32 start = p.has_y != 0u ? p.beta * y_[p.y_off + i * p.y_str] : 0.0f;
            out_[i] = p.alpha * sums[0] + start;
        }
        BARRIER;
    }
} else {
    // 32 outputs per workgroup: thread t takes output t % 32 of the group's and every slices-th step of its
    // column, from step t / 32; the slices' sums are then folded in shared memory.
    const u32 outs = 32u, slices = BLOCK / outs;
    const u32 col = LID % outs, slice = LID / outs;
    for (u32 g = WG * outs; g < p.m; g += GROUPS * outs) {
        const u32 i = g + col;
        f32 sum = 0.0f;
        if (i < p.m) {
            // The offset is computed each step: a running one (++j, at += a_col) gave wrong sums on Vulkan
            // through MoltenVK.
            const u32 first = p.a_off + i * p.a_row;
            for (u32 j = slice; j < p.n; j += slices) {
                sum += a_[first + j * p.a_col] * x_[p.x_off + j * p.x_str];
            }
        }
        sums[LID] = sum;
        BARRIER;
        for (u32 count = slices; count > 1u;) {
            const u32 lower = (count + 1u) / 2u;
            if (slice < count - lower) {
                sums[LID] += sums[LID + lower * outs];
            }
            BARRIER;
            count = lower;
        }
        if (slice == 0u && i < p.m) {
            const f32 start = p.has_y != 0u ? p.beta * y_[p.y_off + i * p.y_str] : 0.0f;
            out_[i] = p.alpha * sums[LID] + start;
        }
        BARRIER;
    }
}
#endif
