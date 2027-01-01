// tril and triu of the contiguous x [..., rows, columns] at x_off into the contiguous out: element (r, c) is
// kept where c - r <= diagonal (OP 0, tril) or c - r >= diagonal (OP 1, triu), else 0. A thread per element,
// the test computed from its index, so no mask tensor is made. f32.
#if MF_PART == 1

struct TriangleParams {
    u32 count, rows, columns, x_off;
    int diagonal;
};

#elif MF_PART == 2
MF_IN(0, f32, x_)
MF_OUT(1, f32, out_)
MF_PARAMS(TriangleParams)

#elif MF_PART == 4
const int op = OP;
for (u32 t = GID; t < p.count; t += NTHREADS) {
    const int offset = int(t % p.columns) - int((t / p.columns) % p.rows);
    const bool keep = op == 0 ? offset <= p.diagonal : offset >= p.diagonal;
    out_[t] = keep ? x_[p.x_off + t] : 0.0f;
}
#endif
