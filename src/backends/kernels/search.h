// Binary search (searchsorted, bucketize): out[i] (i64) is where values[i] goes in its row of the
// contiguous sorted [rows, m] (one row for every value when rows is 1, else row i / per_row): the first
// place whose element is not less (right: greater) than it, NaN largest, as std::lower_bound (upper_bound).
#if MF_PART == 1

struct SearchParams {
    u32 count, m, per_row, rows, right;
};

MF_FN bool mf_less(XC a, XC b) { return a < b || (a == a && b != b); }

#elif MF_PART == 2
MF_IN(0, X_T, sorted_)
MF_IN(1, X_T, values_)
MF_OUT(2, i64, out_)
MF_PARAMS(SearchParams)

#elif MF_PART == 4
for (u32 i = GID; i < p.count; i += NTHREADS) {
    const u32 row = p.rows == 1u ? 0u : (i / p.per_row) * p.m;
    const XC v = XC(values_[i]);
    u32 low = 0u, high = p.m;
    while (low < high) {
        const u32 mid = low + (high - low) / 2u;
        const XC s = XC(sorted_[row + mid]);
        const bool go_right = p.right != 0u ? !mf_less(v, s) : mf_less(s, v);
        if (go_right) {
            low = mid + 1u;
        } else {
            high = mid;
        }
    }
    out_[i] = i64(low);
}
#endif
