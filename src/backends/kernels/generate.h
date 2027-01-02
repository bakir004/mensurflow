// Tensors made from each element's index i, into the contiguous out of O_ID: OP 0 arange (start + i step;
// f32 from a and b, integers from the 64-bit start and step), 1 uniform in [a, b), 2 normal (mean a,
// stddev b), 3 bernoulli (bool, true with probability a). The random ones hash (seed, i) with splitmix64 as
// the CPU does (src/ops/random/random.cpp), so a seed gives the same stream on every device, up to the f32
// rounding of the GPU's math (the CPU computes in double).
#if MF_PART == 1

struct GenerateParams {
    u32 n, seed_lo, seed_hi, start_lo, start_hi, step_lo, step_hi;
    f32 a, b;
};

// A 64-bit number from its 32-bit halves (GLSL has no 64-bit literals without its extension's suffix).
MF_FN u64 mf_u64(u32 high, u32 low) { return (u64(high) << 32) | u64(low); }

MF_FN u64 mf_mix(u64 seed, u64 i) {
    u64 z = seed * mf_u64(0xd1b54a32u, 0xd192ed03u) + i * mf_u64(0x9e3779b9u, 0x7f4a7c15u);
    z = (z ^ (z >> 30)) * mf_u64(0xbf58476du, 0x1ce4e5b9u);
    z = (z ^ (z >> 27)) * mf_u64(0x94d049bbu, 0x133111ebu);
    return z ^ (z >> 31);
}

// [0, 1) from the hash's top 24 bits, every one an exact f32.
MF_FN f32 mf_unit(u64 seed, u64 i) { return f32(u32(mf_mix(seed, i) >> 40)) * 5.9604644775390625e-8f; }

// The largest f32 below x (C's nextafter(x, -infinity)).
MF_FN f32 mf_below(f32 x) {
    const u32 bits = mf_float_bits(x);
    return x > 0.0f ? mf_bits_float(bits - 1u) : x < 0.0f ? mf_bits_float(bits + 1u) : mf_bits_float(0x80000001u);
}

#elif MF_PART == 2
MF_OUT(0, O_T, out_)
MF_PARAMS(GenerateParams)

#elif MF_PART == 4
const int op = OP;
const u64 seed = mf_u64(p.seed_hi, p.seed_lo);
for (u32 i = GID; i < p.n; i += NTHREADS) {
#if O_ID == 0
    if (op == 0) {
        out_[i] = p.a + f32(i) * p.b;
    } else if (op == 1) {
        const f32 r = p.a + (p.b - p.a) * mf_unit(seed, u64(i));
        out_[i] = p.a == p.b ? p.a : (r >= p.b ? mf_below(p.b) : r);
    } else {
        const f32 u1 = 1.0f - mf_unit(seed, u64(2u) * u64(i)), u2 = mf_unit(seed, u64(2u) * u64(i) + u64(1u));
        out_[i] = p.a + p.b * sqrt(-2.0f * log(u1)) * cos(6.283185307179586f * u2);
    }
#elif O_ID == 3
    out_[i] = u8(mf_unit(seed, u64(i)) < p.a ? 1u : 0u);
#else
    if (op == 3) { // the hash's top 64 - a bits: randperm's sort keys (O_ID 2)
        out_[i] = O_T(i64(mf_mix(seed, u64(i)) >> u32(p.a)));
    } else {
        const i64 start = i64(mf_u64(p.start_hi, p.start_lo));
        const i64 step = i64(mf_u64(p.step_hi, p.step_lo));
        out_[i] = O_T(start + i64(i) * step);
    }
#endif
}
#endif
