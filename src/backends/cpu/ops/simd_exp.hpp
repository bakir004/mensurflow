// exp for float32 in AVX2 + FMA (8 lanes) and a scalar twin that performs exactly the same
// operations, so a kernel can run its main loop in vectors and its tail in scalars and still give
// the bits it would give with any other split. Cephes' expf: x = n ln2 + r with |r| <= ln2 / 2,
// a degree-5 polynomial for e^r, then 2^n from the exponent bits. Error about 1 ulp against the
// exact value (std::exp is about 0.5 ulp). Inputs below -87.3 give 0 (no subnormal results), above
// 88.7 give +inf, NaN gives NaN.
//
// Use exp_avx2_available() to choose at run time; kernels that promise the same bits in their
// sequential and parallel versions must make the same choice in both.
#pragma once

#include "backends/cpu/ops/gemm/gemm_packed.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#define MENSURFLOW_EXP_AVX2 1
#include <immintrin.h>
#endif

#if defined(_MSC_VER)
#define MENSURFLOW_EXP_TARGET
#else
#define MENSURFLOW_EXP_TARGET __attribute__((target("avx2,fma")))
#endif

namespace mensurflow::cpu::simd {

namespace exp_constants {
constexpr float hi = 88.7228394f;   // above: +inf
constexpr float lo = -87.3365479f;  // below: 0
constexpr float log2e = 1.44269504088896341f;
constexpr float c1 = 0.693359375f;  // ln 2 split in two for an exact reduction
constexpr float c2 = -2.12194440e-4f;
constexpr float p0 = 1.9875691500e-4f;
constexpr float p1 = 1.3981999507e-3f;
constexpr float p2 = 8.3334519073e-3f;
constexpr float p3 = 4.1665795894e-2f;
constexpr float p4 = 1.6666665459e-1f;
constexpr float p5 = 5.0000001201e-1f;
} // namespace exp_constants

inline bool exp_avx2_available() {
#ifdef MENSURFLOW_EXP_AVX2
    return packed_gemm_supported();
#else
    return false;
#endif
}

// The scalar twin. std::fma keeps the rounding of the vector FMA.
inline float exp_scalar(float x) {
    using namespace exp_constants;
    if (x != x) {
        return x;
    }
    if (x > hi) {
        return INFINITY;
    }
    if (x < lo) {
        return 0.0f;
    }
    const float n = std::floor(std::fma(x, log2e, 0.5f));
    float r = std::fma(n, -c1, x);
    r = std::fma(n, -c2, r);
    float y = p0;
    y = std::fma(y, r, p1);
    y = std::fma(y, r, p2);
    y = std::fma(y, r, p3);
    y = std::fma(y, r, p4);
    y = std::fma(y, r, p5);
    y = std::fma(y, r * r, r + 1.0f);
    const std::int32_t bits = (static_cast<std::int32_t>(n) + 127) << 23;
    float scale;
    std::memcpy(&scale, &bits, sizeof scale);
    return y * scale;
}

#ifdef MENSURFLOW_EXP_AVX2
MENSURFLOW_EXP_TARGET inline __m256 exp_avx2(__m256 x) {
    using namespace exp_constants;
    const __m256 too_low = _mm256_cmp_ps(x, _mm256_set1_ps(lo), _CMP_LT_OQ);
    const __m256 too_high = _mm256_cmp_ps(x, _mm256_set1_ps(hi), _CMP_GT_OQ);
    const __m256 is_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    // Clamped so the exponent arithmetic stays in range; the masks fix the ends afterwards.
    const __m256 xc = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(lo)), _mm256_set1_ps(hi));
    const __m256 n = _mm256_floor_ps(_mm256_fmadd_ps(xc, _mm256_set1_ps(log2e), _mm256_set1_ps(0.5f)));
    __m256 r = _mm256_fmadd_ps(n, _mm256_set1_ps(-c1), xc);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(-c2), r);
    __m256 y = _mm256_set1_ps(p0);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(p1));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(p2));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(p3));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(p4));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(p5));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    const __m256i bits = _mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    y = _mm256_mul_ps(y, _mm256_castsi256_ps(bits));
    y = _mm256_blendv_ps(y, _mm256_setzero_ps(), too_low);
    y = _mm256_blendv_ps(y, _mm256_set1_ps(INFINITY), too_high);
    return _mm256_blendv_ps(y, x, is_nan);
}
#endif

} // namespace mensurflow::cpu::simd
