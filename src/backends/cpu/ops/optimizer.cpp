// CPU SGD, Adam and AdamW: one loop over the elements, parallelized by OpenMP above the cutoff.
// Every element is independent, so the result is the same on any number of threads.
//
// Each update has a portable loop (the compiler vectorizes it for the baseline SSE2 build) and an
// AVX2 version for x86-64, selected at run time (see optimizer.hpp). The AVX2 version does exactly the
// operations of the portable one in the same order, with separate multiply and add (no FMA), so the
// two give identical bits.
#include "backends/cpu/ops/optimizer.hpp"

#include "backends/cpu/ops/gemm/gemm_packed.hpp"
#include "backends/cpu/parallel.hpp"
#include "backends/cpu/threads.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

#if defined(__x86_64__) || defined(_M_X64)
#define MENSURFLOW_OPTIMIZER_AVX2 1
#include <immintrin.h>
#endif

// AVX2 without FMA on purpose. With "avx2,fma" GCC and Clang fuse a * b + c into one rounding by default
// (-ffp-contract=fast), including in the scalar tail of these functions, and the results would no longer
// match the portable loop bit for bit. Without the fma target the compiler cannot emit FMA here.
// That is not enough when the whole file is compiled with FMA (-march=native, -mfma): the fusing is then
// possible in both versions and happens differently in each, so CMakeLists.txt also compiles this file
// with -ffp-contract=off.
#if defined(_MSC_VER)
#define MENSURFLOW_OPTIMIZER_TARGET
#else
#define MENSURFLOW_OPTIMIZER_TARGET __attribute__((target("avx2")))
#endif

namespace mensurflow::cpu {

namespace {

std::atomic<bool> avx2_switch{true};

// ---- SGD ---------------------------------------------------------------------------------------

template <bool Momentum>
void sgd_range(float* p, const float* g, float* velocity, std::int64_t begin, std::int64_t end,
               float lr, float momentum, float weight_decay) {
    for (std::int64_t i = begin; i < end; ++i) {
        if (Momentum) {
            const float v = momentum * velocity[i] + (g[i] + weight_decay * p[i]);
            velocity[i] = v;
            p[i] -= lr * v;
        } else {
            p[i] -= lr * (g[i] + weight_decay * p[i]);
        }
    }
}

template <bool Momentum>
void sgd_portable(float* p, const float* g, float* velocity, std::int64_t n, float lr,
                  float momentum, float weight_decay) {
    MENSURFLOW_PARALLEL_FOR(if (n > parallel_threshold))
    for (std::int64_t i = 0; i < n; ++i) {
        if (Momentum) {
            const float v = momentum * velocity[i] + (g[i] + weight_decay * p[i]);
            velocity[i] = v;
            p[i] -= lr * v;
        } else {
            p[i] -= lr * (g[i] + weight_decay * p[i]);
        }
    }
}

// ---- Adam / AdamW ------------------------------------------------------------------------------

struct AdamCoefficients {
    float lr, beta1, beta2, eps, weight_decay;
    float step_size;    // lr / (1 - beta1^step)
    float inv_sqrt_bc2; // 1 / sqrt(1 - beta2^step)
    float keep;         // AdamW's decoupled shrink, 1 - lr * weight_decay
    float one_minus_beta1, one_minus_beta2;
};

AdamCoefficients adam_coefficients(float lr, float beta1, float beta2, float eps,
                                   float weight_decay, std::int64_t step) {
    // Bias corrections in double: beta^step for a large step is a tiny difference from 1.
    const double t = static_cast<double>(step);
    AdamCoefficients c{};
    c.lr = lr;
    c.beta1 = beta1;
    c.beta2 = beta2;
    c.eps = eps;
    c.weight_decay = weight_decay;
    c.step_size = static_cast<float>(lr / (1.0 - std::pow(static_cast<double>(beta1), t)));
    c.inv_sqrt_bc2 =
        static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(static_cast<double>(beta2), t)));
    c.keep = 1.0f - lr * weight_decay;
    c.one_minus_beta1 = 1.0f - beta1;
    c.one_minus_beta2 = 1.0f - beta2;
    return c;
}

template <bool Decoupled>
inline void adam_element(float* p, const float* g, float* m, float* v, std::int64_t i,
                         const AdamCoefficients& c) {
    const float grad = Decoupled ? g[i] : g[i] + c.weight_decay * p[i];
    const float mi = c.beta1 * m[i] + c.one_minus_beta1 * grad;
    const float vi = c.beta2 * v[i] + c.one_minus_beta2 * grad * grad;
    m[i] = mi;
    v[i] = vi;
    const float denom = std::sqrt(vi) * c.inv_sqrt_bc2 + c.eps;
    const float base = Decoupled ? p[i] * c.keep : p[i];
    p[i] = base - c.step_size * mi / denom;
}

template <bool Decoupled>
void adam_portable(float* p, const float* g, float* m, float* v, std::int64_t n,
                   const AdamCoefficients& c) {
    MENSURFLOW_PARALLEL_FOR(if (n > parallel_threshold))
    for (std::int64_t i = 0; i < n; ++i) {
        adam_element<Decoupled>(p, g, m, v, i, c);
    }
}

// ---- AVX2 --------------------------------------------------------------------------------------
#ifdef MENSURFLOW_OPTIMIZER_AVX2

template <bool Momentum>
MENSURFLOW_OPTIMIZER_TARGET void sgd_avx2(float* p, const float* g, float* velocity, std::int64_t n,
                                          float lr, float momentum, float weight_decay) {
    const std::int64_t blocks = n / 8;
    const __m256 vlr = _mm256_set1_ps(lr);
    const __m256 vmomentum = _mm256_set1_ps(momentum);
    const __m256 vdecay = _mm256_set1_ps(weight_decay);
    MENSURFLOW_PARALLEL_FOR(if (n > parallel_threshold))
    for (std::int64_t b = 0; b < blocks; ++b) {
        const std::int64_t i = b * 8;
        const __m256 pv = _mm256_loadu_ps(p + i);
        const __m256 update = _mm256_add_ps(_mm256_loadu_ps(g + i), _mm256_mul_ps(vdecay, pv));
        if (Momentum) {
            const __m256 v =
                _mm256_add_ps(_mm256_mul_ps(vmomentum, _mm256_loadu_ps(velocity + i)), update);
            _mm256_storeu_ps(velocity + i, v);
            _mm256_storeu_ps(p + i, _mm256_sub_ps(pv, _mm256_mul_ps(vlr, v)));
        } else {
            _mm256_storeu_ps(p + i, _mm256_sub_ps(pv, _mm256_mul_ps(vlr, update)));
        }
    }
    sgd_range<Momentum>(p, g, velocity, blocks * 8, n, lr, momentum, weight_decay);
}

template <bool Decoupled>
MENSURFLOW_OPTIMIZER_TARGET void adam_avx2(float* p, const float* g, float* m, float* v,
                                           std::int64_t n, const AdamCoefficients& c) {
    const std::int64_t blocks = n / 8;
    const __m256 vbeta1 = _mm256_set1_ps(c.beta1);
    const __m256 vbeta2 = _mm256_set1_ps(c.beta2);
    const __m256 vomb1 = _mm256_set1_ps(c.one_minus_beta1);
    const __m256 vomb2 = _mm256_set1_ps(c.one_minus_beta2);
    const __m256 vdecay = _mm256_set1_ps(c.weight_decay);
    const __m256 vkeep = _mm256_set1_ps(c.keep);
    const __m256 vstep = _mm256_set1_ps(c.step_size);
    const __m256 vinv = _mm256_set1_ps(c.inv_sqrt_bc2);
    const __m256 veps = _mm256_set1_ps(c.eps);
    MENSURFLOW_PARALLEL_FOR(if (n > parallel_threshold))
    for (std::int64_t b = 0; b < blocks; ++b) {
        const std::int64_t i = b * 8;
        const __m256 pv = _mm256_loadu_ps(p + i);
        const __m256 gv = _mm256_loadu_ps(g + i);
        const __m256 grad = Decoupled ? gv : _mm256_add_ps(gv, _mm256_mul_ps(vdecay, pv));
        const __m256 mi = _mm256_add_ps(_mm256_mul_ps(vbeta1, _mm256_loadu_ps(m + i)),
                                        _mm256_mul_ps(vomb1, grad));
        const __m256 vi = _mm256_add_ps(_mm256_mul_ps(vbeta2, _mm256_loadu_ps(v + i)),
                                        _mm256_mul_ps(_mm256_mul_ps(vomb2, grad), grad));
        _mm256_storeu_ps(m + i, mi);
        _mm256_storeu_ps(v + i, vi);
        const __m256 denom = _mm256_add_ps(_mm256_mul_ps(_mm256_sqrt_ps(vi), vinv), veps);
        const __m256 base = Decoupled ? _mm256_mul_ps(pv, vkeep) : pv;
        _mm256_storeu_ps(p + i,
                         _mm256_sub_ps(base, _mm256_div_ps(_mm256_mul_ps(vstep, mi), denom)));
    }
    for (std::int64_t i = blocks * 8; i < n; ++i) {
        adam_element<Decoupled>(p, g, m, v, i, c);
    }
}

#endif // MENSURFLOW_OPTIMIZER_AVX2

} // namespace

bool optimizer_avx2_available() {
#ifdef MENSURFLOW_OPTIMIZER_AVX2
    return packed_gemm_supported();
#else
    return false;
#endif
}

void set_optimizer_avx2(bool enabled) { avx2_switch.store(enabled); }

bool optimizer_avx2_enabled() { return optimizer_avx2_available() && avx2_switch.load(); }

void sgd_f32(float* p, const float* g, float* velocity, std::int64_t n, float lr, float momentum,
             float weight_decay) {
#ifdef MENSURFLOW_OPTIMIZER_AVX2
    if (optimizer_avx2_enabled()) {
        if (velocity != nullptr) {
            sgd_avx2<true>(p, g, velocity, n, lr, momentum, weight_decay);
        } else {
            sgd_avx2<false>(p, g, velocity, n, lr, momentum, weight_decay);
        }
        return;
    }
#endif
    if (velocity != nullptr) {
        sgd_portable<true>(p, g, velocity, n, lr, momentum, weight_decay);
    } else {
        sgd_portable<false>(p, g, velocity, n, lr, momentum, weight_decay);
    }
}

void adam_f32(float* p, const float* g, float* m, float* v, std::int64_t n, float lr, float beta1,
              float beta2, float eps, float weight_decay, std::int64_t step, bool decoupled) {
    const AdamCoefficients c = adam_coefficients(lr, beta1, beta2, eps, weight_decay, step);
#ifdef MENSURFLOW_OPTIMIZER_AVX2
    if (optimizer_avx2_enabled()) {
        if (decoupled) {
            adam_avx2<true>(p, g, m, v, n, c);
        } else {
            adam_avx2<false>(p, g, m, v, n, c);
        }
        return;
    }
#endif
    if (decoupled) {
        adam_portable<true>(p, g, m, v, n, c);
    } else {
        adam_portable<false>(p, g, m, v, n, c);
    }
}

// ------------------------------------------------------------------ gradient clipping

namespace {

constexpr std::int64_t norm_block = 1 << 14;

// Sums of squares (p = 2) or absolute values (p = 1) over [begin, end): eight float lanes over
// stretches of 1024 elements (so a lane adds at most 128 terms in float, and the compiler can
// keep the lanes in vector registers), each stretch added to a double total.
template <bool Squares> double lane_sum(const float* g, std::int64_t begin, std::int64_t end) {
    constexpr std::int64_t lanes = 8;
    constexpr std::int64_t stretch = 1024;
    double total = 0.0;
    for (std::int64_t s = begin; s < end; s += stretch) {
        const std::int64_t e = std::min(end, s + stretch);
        float acc[lanes] = {};
        std::int64_t i = s;
        for (; i + lanes <= e; i += lanes) {
            for (std::int64_t k = 0; k < lanes; ++k) {
                const float v = g[i + k];
                acc[k] += Squares ? v * v : std::fabs(v);
            }
        }
        for (; i < e; ++i) {
            const float v = g[i];
            acc[0] += Squares ? v * v : std::fabs(v);
        }
        for (std::int64_t k = 0; k < lanes; ++k) {
            total += static_cast<double>(acc[k]);
        }
    }
    return total;
}

// The p-th power sum of |g| over [begin, end), or the largest |g| for p = infinity.
double power_sum(const float* g, std::int64_t begin, std::int64_t end, double p) {
    double sum = 0.0;
    if (std::isinf(p)) {
        for (std::int64_t i = begin; i < end; ++i) {
            const double v = std::fabs(static_cast<double>(g[i]));
            sum = v > sum || std::isnan(v) ? (std::isnan(sum) ? sum : v) : sum;
        }
    } else if (p == 2.0) {
        sum = lane_sum<true>(g, begin, end);
    } else if (p == 1.0) {
        sum = lane_sum<false>(g, begin, end);
    } else {
        for (std::int64_t i = begin; i < end; ++i) {
            sum += std::pow(std::fabs(static_cast<double>(g[i])), p);
        }
    }
    return sum;
}

float gradient_norm(bool parallel, const float* g, std::int64_t n, double p) {
    const bool infinity = std::isinf(p);
    auto map = [&](std::int64_t begin, std::int64_t end) { return power_sum(g, begin, end, p); };
    auto combine = [infinity](double a, double b) {
        if (!infinity) {
            return a + b;
        }
        return std::isnan(a) || b > a || std::isnan(b) ? (std::isnan(a) ? a : b) : a;
    };
    double total = 0.0;
    if (parallel) {
        total = parallel_reduce(n, norm_block, 0.0, map, combine, 2);
    } else {
        for (std::int64_t begin = 0; begin < n; begin += norm_block) {
            total = combine(total, map(begin, std::min(n, begin + norm_block)));
        }
    }
    if (infinity || p == 1.0) {
        return static_cast<float>(total);
    }
    return static_cast<float>(p == 2.0 ? std::sqrt(total) : std::pow(total, 1.0 / p));
}

void gradient_scale(bool parallel, const float* g, float* out, std::int64_t n, float scale) {
    auto body = [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            out[i] = g[i] * scale;
        }
    };
    if (parallel) {
        parallel_for(n, parallel_threshold, body);
    } else if (n > 0) {
        body(0, n);
    }
}

} // namespace

float gradient_norm_f32_sequential(const float* g, std::int64_t n, double norm_type) {
    return gradient_norm(false, g, n, norm_type);
}

float gradient_norm_f32_parallel(const float* g, std::int64_t n, double norm_type) {
    return gradient_norm(true, g, n, norm_type);
}

void gradient_scale_f32_sequential(const float* g, float* out, std::int64_t n, float scale) {
    gradient_scale(false, g, out, n, scale);
}

void gradient_scale_f32_parallel(const float* g, float* out, std::int64_t n, float scale) {
    gradient_scale(true, g, out, n, scale);
}

} // namespace mensurflow::cpu
