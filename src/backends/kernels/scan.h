// Running sums (OP 0) or products (OP 1) along one axis of the contiguous x [outer, size, inner] into out
// (x's shape; f32 for f32, else i64, O_ID). One workgroup per (line, piece): a line is cut into `pieces`
// pieces of `piece` elements, each scanned in chunks of BLOCK elements (a Hillis-Steele scan in shared
// memory, then the chunk's total carried into the next). With carries (has_carry), piece k starts from
// carry_[line * pieces + k -+ 1]: the running total of the pieces before it, which the caller scanned first;
// without, every line is one piece. reverse scans from the end of each line.
#if MF_PART == 1

struct ScanParams {
    u32 lines, size, inner, piece, pieces, reverse, has_carry;
};

#if X_ID == 0
#define ACC f32
#else
#define ACC i64
#endif

MF_FN ACC mf_scan_combine(int op, ACC a, ACC b) { return op == 1 ? a * b : a + b; }

#elif MF_PART == 2
MF_IN(0, X_T, x_)
MF_IN(1, O_T, carry_)
MF_OUT(2, O_T, out_)
MF_PARAMS(ScanParams)

#elif MF_PART == 3
MF_SHARED(ACC, partial, 1024)

#elif MF_PART == 4
const int op = OP;
const ACC identity = op == 1 ? ACC(1) : ACC(0);
const u32 total = p.lines * p.pieces;
for (u32 g = WG; g < total; g += GROUPS) {
    const u32 line = g / p.pieces, piece = g % p.pieces;
    const u32 base = (line / p.inner) * p.size * p.inner + line % p.inner;
    const u32 first = piece * p.piece, end = min(p.size, first + p.piece);
    ACC carry = identity;
    if (p.has_carry != 0u) {
        const bool has_before = p.reverse != 0u ? piece + 1u < p.pieces : piece > 0u;
        if (has_before) {
            carry = ACC(carry_[p.reverse != 0u ? g + 1u : g - 1u]);
        }
    }
    for (u32 c = 0u; c < end - first; c += BLOCK) { // c counts in scan order from the piece's start
        const u32 t = c + LID;
        const u32 j = p.reverse != 0u ? end - 1u - t : first + t; // element index along the line
        const bool inside = t < end - first;
        partial[LID] = inside ? ACC(XC(x_[base + j * p.inner])) : identity;
        BARRIER;
        for (u32 s = 1u; s < BLOCK; s *= 2u) {
            const ACC before = LID >= s ? partial[LID - s] : identity;
            BARRIER;
            partial[LID] = mf_scan_combine(op, partial[LID], before);
            BARRIER;
        }
        if (inside) {
            out_[base + j * p.inner] = O_T(mf_scan_combine(op, carry, partial[LID]));
        }
        carry = mf_scan_combine(op, carry, partial[BLOCK - 1u]);
        BARRIER;
    }
}
#endif
