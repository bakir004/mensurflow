// Sorting long lines with a least-significant-digit radix sort (sort, argsort, unique: lines longer than
// sort.h's bitonic network takes in shared memory). Line `line` of the contiguous x [outer, size, inner]
// has its elements `inner` apart. Each element gets an unsigned key that orders as sort.h does (NaN largest,
// -0 as 0; descending inverts the key), taken MF_RADIX_BITS at a time from the lowest: a pass moves every
// element to its place by that digit, keeping the order of equal digits, so after the last pass every line
// is sorted with ties in their original order, the CPU's stable sort exactly. All lines are sorted at
// once: the line number is the key's top digits, moved in passes after the value's.
//   OP 0 load:  keys_/index_ [lines·size] from x; an element's index is its position line·size + j
//   OP 1 count: each tile's digit counts, counts_[digit · tiles + tile]
//   OP 2 move:  each element of keys_/index_ to its place in moved_keys_/moved_index_: the elements with
//               smaller digits, then those of its digit in earlier tiles (offsets_, the running sum of
//               counts_, less the tile's own count), then those before it in its own tile. The tile is
//               first ordered by digit in shared memory, then written out in that order, so neighbouring
//               threads write neighbouring places of a digit's run (coalesced) instead of scattering
//   OP 3 store: values_ and indices_ (i64, j) from the sorted keys_/index_
//   OP 4 plan:  for each tile, a bit per value digit that differs somewhere from element 0's, in counts_
//               [tile]: the caller skips the passes of digits every element shares (i64 keys of small
//               values, which would otherwise take 16 passes)
// A tile is BLOCK · MF_RADIX_ITEMS consecutive elements. The move takes each thread's MF_RADIX_ITEMS of them
// in a row, so the threads' elements follow each other and counting them thread by thread keeps their
// order; the count and the plan need no order, so their threads read side by side (coalesced). BLOCK is at
// most 128: the counts of a tile take MF_RADIX_DIGITS · BLOCK words of shared memory.
#if MF_PART == 1

struct RadixParams {
    u32 lines, size, inner, n, tiles, shift, value_bits, descending;
};

#define MF_RADIX_BITS 4u
#define MF_RADIX_DIGITS 16u
#define MF_RADIX_ITEMS 8u

// The low and high 32 bits of a value's key: unsigned, ordered as the values.
#if X_ID == 0
MF_FN u32 mf_key_low(XC v) {
    if (isnan(v)) {
        return 0xffffffffu;
    }
    const u32 b = v == 0.0f ? 0u : mf_float_bits(v); // -0 sorts with 0
    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}
MF_FN u32 mf_key_high(XC v) { return 0u; }
#elif X_ID == 1
MF_FN u32 mf_key_low(XC v) { return u32(v) ^ 0x80000000u; }
MF_FN u32 mf_key_high(XC v) { return 0u; }
#elif X_ID == 2
MF_FN u32 mf_key_low(XC v) { return u32(u64(v) & u64(0xffffffffu)); }
MF_FN u32 mf_key_high(XC v) { return u32(u64(v) >> 32) ^ 0x80000000u; }
#else
MF_FN u32 mf_key_low(XC v) { return u32(v); }
MF_FN u32 mf_key_high(XC v) { return 0u; }
#endif

// The digit at `shift` of an element: its value's key, or past value_bits its line (position / size).
MF_FN u32 mf_digit(XC v, u32 position, u32 shift, u32 value_bits, u32 size, bool descending) {
    if (shift >= value_bits) {
        return ((position / size) >> (shift - value_bits)) & (MF_RADIX_DIGITS - 1u);
    }
    u32 key = shift < 32u ? mf_key_low(v) >> shift : mf_key_high(v) >> (shift - 32u);
    return (descending ? ~key : key) & (MF_RADIX_DIGITS - 1u);
}

#elif MF_PART == 2
MF_IN(0, X_T, x_)
MF_OUT(1, X_T, keys_)
MF_OUT(2, i32, index_)
MF_OUT(3, X_T, moved_keys_)
MF_OUT(4, i32, moved_index_)
MF_OUT(5, i32, counts_)
MF_IN(6, i32, offsets_)
MF_OUT(7, X_T, values_)
MF_OUT(8, i64, indices_)
MF_PARAMS(RadixParams)

#elif MF_PART == 3
MF_SHARED(u32, tally, 2048) // MF_RADIX_DIGITS · BLOCK: digit d of thread t at d · BLOCK + t
MF_SHARED(u32, totals, 128)
MF_SHARED(u32, bases, 16)
MF_SHARED(XC, staged_keys, 1024) // a tile (BLOCK · MF_RADIX_ITEMS) ordered by digit
MF_SHARED(i32, staged_index, 1024)

#elif MF_PART == 4
const int op = OP;
const bool descending = p.descending != 0u;
const bool by_line = p.shift >= p.value_bits;
if (op == 0 || op == 3) {
    for (u32 t = GID; t < p.n; t += NTHREADS) {
        const u32 line = t / p.size, j = t % p.size;
        const u32 at = (line / p.inner) * p.size * p.inner + line % p.inner + j * p.inner;
        if (op == 0) {
            keys_[t] = x_[at];
            index_[t] = i32(t);
        } else {
            values_[at] = keys_[t];
            indices_[at] = i64(u32(index_[t]) % p.size);
        }
    }
    return;
}
// The digit of element t (the caller knows t < n).
#define MF_DIGIT_OF(t) mf_digit(XC(keys_[t]), by_line ? u32(index_[t]) : 0u, p.shift, p.value_bits, p.size, descending)
const u32 tile_size = BLOCK * MF_RADIX_ITEMS;
for (u32 tile = WG; tile < p.tiles; tile += GROUPS) {
    if (op == 4) {
        const XC reference = XC(keys_[0]);
        u32 differs = 0u;
        for (u32 t = tile * tile_size + LID; t < min((tile + 1u) * tile_size, p.n); t += BLOCK) {
            const XC v = XC(keys_[t]);
            for (u32 s = 0u; s < p.value_bits; s += MF_RADIX_BITS) {
                if (mf_digit(v, 0u, s, p.value_bits, p.size, false) != mf_digit(reference, 0u, s, p.value_bits, p.size, false)) {
                    differs |= 1u << (s / MF_RADIX_BITS);
                }
            }
        }
        totals[LID] = differs;
        BARRIER;
        if (LID == 0u) {
            for (u32 s = 1u; s < BLOCK; ++s) {
                differs |= totals[s];
            }
            counts_[tile] = i32(differs);
        }
        BARRIER;
        continue;
    }
    for (u32 d = 0u; d < MF_RADIX_DIGITS; ++d) {
        tally[d * BLOCK + LID] = 0u;
    }
    if (op == 1) {
        for (u32 t = tile * tile_size + LID; t < min((tile + 1u) * tile_size, p.n); t += BLOCK) {
            tally[MF_DIGIT_OF(t) * BLOCK + LID] += 1u; // this thread's own slots: no race
        }
        BARRIER;
        // Digit LID % 16's slots summed by BLOCK / 16 threads, a slice each, then their sums by one.
        const u32 d = LID % MF_RADIX_DIGITS, slice = LID / MF_RADIX_DIGITS, slices = BLOCK / MF_RADIX_DIGITS;
        u32 sum = 0u;
        for (u32 s = slice; s < BLOCK; s += slices) {
            sum += tally[d * BLOCK + s];
        }
        totals[LID] = sum;
        BARRIER;
        if (LID < MF_RADIX_DIGITS) {
            for (u32 s = 1u; s < slices; ++s) {
                sum += totals[s * MF_RADIX_DIGITS + LID];
            }
            counts_[LID * p.tiles + tile] = i32(sum);
        }
        BARRIER;
        continue;
    }
    const u32 first = (tile * BLOCK + LID) * MF_RADIX_ITEMS;
    for (u32 t = first; t < min(first + MF_RADIX_ITEMS, p.n); ++t) {
        tally[MF_DIGIT_OF(t) * BLOCK + LID] += 1u;
    }
    BARRIER;
    // Move: the tally turned into its exclusive running sum in digit-major order, so slot (d, t) counts the
    // tile's elements with a smaller digit and those of digit d in threads before t. Each thread sums its
    // MF_RADIX_DIGITS consecutive slots, the threads' totals are scanned, and each adds the total before it.
    u32 run = 0u;
    for (u32 e = LID * MF_RADIX_DIGITS; e < (LID + 1u) * MF_RADIX_DIGITS; ++e) {
        const u32 c = tally[e];
        tally[e] = run;
        run += c;
    }
    totals[LID] = run;
    BARRIER;
    for (u32 s = 1u; s < BLOCK; s *= 2u) {
        const u32 before = LID >= s ? totals[LID - s] : 0u;
        BARRIER;
        totals[LID] += before;
        BARRIER;
    }
    const u32 before = LID > 0u ? totals[LID - 1u] : 0u;
    for (u32 e = LID * MF_RADIX_DIGITS; e < (LID + 1u) * MF_RADIX_DIGITS; ++e) {
        tally[e] += before;
    }
    BARRIER;
    if (LID < MF_RADIX_DIGITS) { // where digit LID's elements of this tile start overall, less its start in the tile
        const u32 g = LID * p.tiles + tile;
        bases[LID] = u32(offsets_[g] - counts_[g]) - tally[LID * BLOCK];
    }
    for (u32 t = first; t < min(first + MF_RADIX_ITEMS, p.n); ++t) { // each element to its rank in the tile
        const u32 slot = MF_DIGIT_OF(t) * BLOCK + LID;
        staged_keys[tally[slot]] = XC(keys_[t]);
        staged_index[tally[slot]] = index_[t];
        tally[slot] += 1u;
    }
    BARRIER;
    const u32 in_tile = min(tile_size, p.n - tile * tile_size);
    for (u32 r = LID; r < in_tile; r += BLOCK) { // rank r of digit d goes to bases[d] + r
        const XC v = staged_keys[r];
        const i32 i = staged_index[r];
        const u32 place = bases[mf_digit(v, by_line ? u32(i) : 0u, p.shift, p.value_bits, p.size, descending)] + u32(r);
        moved_keys_[place] = X_T(v);
        moved_index_[place] = i;
    }
    BARRIER;
}
#undef MF_DIGIT_OF
#endif
