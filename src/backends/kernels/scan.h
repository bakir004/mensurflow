// Running sums (OP 0) or products (OP 1) along one axis of the contiguous x [outer, size, inner] into out
// (x's shape; f32 for f32, else i64, O_ID). A line is cut into `pieces` pieces of `piece` elements. With
// carries (has_carry), piece k starts from carry_[line * pieces + k -+ 1]: the running total of the
// pieces before it, which the caller scanned first; without, every line is one piece. reverse scans from
// the end of each line.
//
// Mode 0, lines along memory (inner 1): one workgroup per (line, piece), in tiles of MF_SCAN_TILE
// elements. The workgroup loads a tile into shared memory with neighbouring threads on neighbouring
// elements (coalesced), each thread scans its own MF_SCAN_TILE / BLOCK consecutive elements in place, the
// threads' totals are scanned (Hillis-Steele, log2(BLOCK) steps), and each thread adds the total before
// it. So the shared-memory scan, with its two barriers a step, runs once per tile instead of once per
// BLOCK elements.
// Mode 1, lines across memory (inner > 1): one thread per (line, piece), the threads of a piece on
// neighbouring lines, which are neighbours in memory: each step of the serial scan is one coalesced read.
#if MF_PART == 1

struct ScanParams {
    u32 lines, size, inner, piece, pieces, reverse, has_carry, mode;
};

#if X_ID == 0
#define ACC f32
#else
#define ACC i64
#endif

#define MF_SCAN_TILE 1024u

MF_FN ACC mf_scan_combine(int op, ACC a, ACC b) { return op == 1 ? a * b : a + b; }

#elif MF_PART == 2
MF_IN(0, X_T, x_)
MF_IN(1, O_T, carry_)
MF_OUT(2, O_T, out_)
MF_PARAMS(ScanParams)

#elif MF_PART == 3
MF_SHARED(ACC, tile, 1024)
MF_SHARED(ACC, totals, 1024)

#elif MF_PART == 4
const int op = OP;
const ACC identity = op == 1 ? ACC(1) : ACC(0);
const u32 total = p.lines * p.pieces;
if (p.mode == 1u) { // a thread per (line, piece)
    for (u32 g = GID; g < total; g += NTHREADS) {
        const u32 line = g % p.lines, piece = g / p.lines;
        const u32 base = (line / p.inner) * p.size * p.inner + line % p.inner;
        const u32 first = piece * p.piece, end = min(p.size, first + p.piece);
        ACC acc = identity;
        if (p.has_carry != 0u && (p.reverse != 0u ? piece + 1u < p.pieces : piece > 0u)) {
            acc = ACC(carry_[line * p.pieces + (p.reverse != 0u ? piece + 1u : piece - 1u)]);
        }
        for (u32 t = 0u; t < end - first; ++t) {
            const u32 j = p.reverse != 0u ? end - 1u - t : first + t;
            acc = mf_scan_combine(op, acc, ACC(XC(x_[base + j * p.inner])));
            out_[base + j * p.inner] = O_T(acc);
        }
    }
    return;
}
const u32 items = (MF_SCAN_TILE + BLOCK - 1u) / BLOCK; // consecutive elements a thread scans
const u32 mine = min(LID * items, MF_SCAN_TILE), mine_end = min(mine + items, MF_SCAN_TILE);
for (u32 g = WG; g < total; g += GROUPS) {
    const u32 line = g / p.pieces, piece = g % p.pieces;
    const u32 base = line * p.size;
    const u32 first = piece * p.piece, end = min(p.size, first + p.piece), length = end - first;
    ACC carry = identity;
    if (p.has_carry != 0u && (p.reverse != 0u ? piece + 1u < p.pieces : piece > 0u)) {
        carry = ACC(carry_[p.reverse != 0u ? g + 1u : g - 1u]);
    }
    for (u32 c = 0u; c < length; c += MF_SCAN_TILE) { // c counts in scan order from the piece's start
        for (u32 t = LID; t < MF_SCAN_TILE; t += BLOCK) {
            const u32 j = p.reverse != 0u ? end - 1u - (c + t) : first + c + t;
            tile[t] = c + t < length ? ACC(XC(x_[base + j])) : identity;
        }
        BARRIER;
        ACC run = identity;
        for (u32 t = mine; t < mine_end; ++t) {
            run = mf_scan_combine(op, run, tile[t]);
            tile[t] = run;
        }
        totals[LID] = run;
        BARRIER;
        for (u32 s = 1u; s < BLOCK; s *= 2u) {
            const ACC before = LID >= s ? totals[LID - s] : identity;
            BARRIER;
            totals[LID] = mf_scan_combine(op, totals[LID], before);
            BARRIER;
        }
        const ACC prefix = mf_scan_combine(op, carry, LID > 0u ? totals[LID - 1u] : identity);
        for (u32 t = mine; t < mine_end; ++t) {
            tile[t] = mf_scan_combine(op, prefix, tile[t]);
        }
        carry = mf_scan_combine(op, carry, totals[BLOCK - 1u]);
        BARRIER;
        for (u32 t = LID; t < MF_SCAN_TILE && c + t < length; t += BLOCK) {
            out_[base + (p.reverse != 0u ? end - 1u - (c + t) : first + c + t)] = O_T(tile[t]);
        }
        BARRIER;
    }
}
#endif
