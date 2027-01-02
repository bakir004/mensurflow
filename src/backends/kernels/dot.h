// x·y, the first pass: one partial sum per workgroup, which the reduce kernel then adds up. Thread t of a
// workgroup adds `items` elements BLOCK apart, so neighbouring threads read neighbouring addresses; the
// workgroups walk the vector in steps of the whole grid, so any n works with a capped number of them. The
// workgroup then folds its BLOCK sums (MF_WORKGROUP_FOLD: by subgroup shuffles). f32 only; element i of x
// is x[x_off + i * x_stride], likewise y.
#if MF_PART == 1

struct DotParams {
    u32 n, x_off, x_stride, y_off, y_stride, items;
};

#elif MF_PART == 2
MF_IN(0, f32, x_)
MF_IN(1, f32, y_)
MF_OUT(2, f32, partial_)
MF_PARAMS(DotParams)

#elif MF_PART == 3
MF_SHARED(f32, sums, 128)

#elif MF_PART == 4
const u32 span = BLOCK * p.items;
f32 sum = 0.0f;
for (u32 base = WG * span; base < p.n; base += GROUPS * span) {
    for (u32 i = 0u; i < p.items; ++i) {
        const u32 at = base + i * BLOCK + LID;
        if (at < p.n) {
            sum += x_[p.x_off + at * p.x_stride] * y_[p.y_off + at * p.y_stride];
        }
    }
}
f32 total;
MF_WORKGROUP_FOLD(f32, total, sum, MF_ADD, sums)
if (LID == 0u) {
    partial_[WG] = total;
}
#endif
