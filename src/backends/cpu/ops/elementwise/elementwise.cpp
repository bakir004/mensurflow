// CPU elementwise kernels: one loop per operation. MENSURFLOW_PARALLEL_FOR (threads.hpp) splits
// the loop across threads when the build has OpenMP; its `if` keeps small inputs on one thread.
#include "backends/cpu/ops/elementwise/elementwise.hpp"

#include "backends/cpu/ops/elementwise/parallel_cutoffs.hpp"
#include "backends/cpu/ops/simd_exp.hpp"
#include "backends/cpu/threads.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace mensurflow::cpu {

namespace {

// Unary kernels share traversal, with a separate scheduling cutoff for each operation.
template <ElementwiseOp Op, typename Input, typename Output, typename Function>
void unary_elementwise(const Input* x, Output* out, std::int64_t n, Function apply) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(Op)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = static_cast<Output>(apply(x[i]));
    }
}

double stable_sigmoid(double value) {
    const double z = std::exp(-std::fabs(value));
    return value < 0.0 ? z / (1.0 + z) : 1.0 / (1.0 + z);
}

template <ElementwiseOp Op, typename Input, typename Output, typename Function>
void binary_elementwise(const Input* a, const Input* b, Output* out, std::int64_t n,
                        Function apply) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(Op)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = static_cast<Output>(apply(a[i], b[i]));
    }
}

// Interpret an unsigned bit pattern without an out-of-range signed cast.
template <typename T>
T signed_bits(std::make_unsigned_t<T> bits) {
    using U = std::make_unsigned_t<T>;
    constexpr U maximum = static_cast<U>(std::numeric_limits<T>::max());
    return bits <= maximum ? static_cast<T>(bits) : -1 - static_cast<T>(~bits);
}

template <typename T>
T shift_left_value(T value, T count) {
    using U = std::make_unsigned_t<T>;
    if (count < 0 || count >= std::numeric_limits<U>::digits) {
        return 0;
    }
    return signed_bits<T>(static_cast<U>(value) << count);
}

template <typename T>
T shift_right_value(T value, T count) {
    using U = std::make_unsigned_t<T>;
    if (count < 0 || count >= std::numeric_limits<T>::digits) {
        return value < 0 ? -1 : 0;
    }
    // Complement a negative value before and after shifting to extend its sign.
    return value < 0 ? -1 - static_cast<T>(static_cast<U>(~value) >> count)
                     : static_cast<T>(static_cast<U>(value) >> count);
}

float round_even(float value) {
    const float magnitude = std::abs(value);
    if (!(magnitude < 8388608.0f)) {
        return value;
    }
    const float lower = std::floor(magnitude);
    const float fraction = magnitude - lower;
    const bool odd = static_cast<int>(lower) % 2 != 0;
    return std::copysign(lower + (fraction > 0.5f || (fraction == 0.5f && odd)), value);
}

float python_remainder(float a, float b) {
    const float rest = std::fmod(a, b);
    return rest != 0.0f && ((rest < 0.0f) != (b < 0.0f)) ? rest + b : rest;
}

float floor_quotient(float a, float b) {
    if (b == 0.0f) {
        return a / b;
    }
    const float rest = std::fmod(a, b);
    float quotient = (a - rest) / b;
    if (rest != 0.0f && ((rest < 0.0f) != (b < 0.0f))) {
        quotient -= 1.0f;
    }
    if (quotient == 0.0f) {
        return std::copysign(0.0f, a / b);
    }
    // The remainder gives an integer quotient before floating-point rounding.
    const float lower = std::floor(quotient);
    return quotient - lower > 0.5f ? lower + 1.0f : lower;
}

} // namespace

void eq_f32(const float* a, const float* b, std::uint8_t* out, std::int64_t n) {
    binary_elementwise<ElementwiseOp::eq>(a, b, out, n, [](float x, float y) { return x == y; });
}

void ne_f32(const float* a, const float* b, std::uint8_t* out, std::int64_t n) {
    binary_elementwise<ElementwiseOp::ne>(a, b, out, n, [](float x, float y) { return x != y; });
}

void lt_f32(const float* a, const float* b, std::uint8_t* out, std::int64_t n) {
    binary_elementwise<ElementwiseOp::lt>(a, b, out, n, [](float x, float y) { return x < y; });
}

void le_f32(const float* a, const float* b, std::uint8_t* out, std::int64_t n) {
    binary_elementwise<ElementwiseOp::le>(a, b, out, n, [](float x, float y) { return x <= y; });
}

void gt_f32(const float* a, const float* b, std::uint8_t* out, std::int64_t n) {
    binary_elementwise<ElementwiseOp::gt>(a, b, out, n, [](float x, float y) { return x > y; });
}

void ge_f32(const float* a, const float* b, std::uint8_t* out, std::int64_t n) {
    binary_elementwise<ElementwiseOp::ge>(a, b, out, n, [](float x, float y) { return x >= y; });
}

void where_f32(const std::uint8_t* condition, const float* x, const float* y, float* out,
               std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::where)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = condition[i] != 0 ? x[i] : y[i];
    }
}

void add_f32(const float* a, const float* b, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::add)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

void sub_f32(const float* a, const float* b, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::sub)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = a[i] - b[i];
    }
}

void mul_f32(const float* a, const float* b, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::mul)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = a[i] * b[i];
    }
}

void div_f32(const float* a, const float* b, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::div)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = a[i] / b[i];
    }
}

void pow_f32(const float* a, const float* b, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::pow)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = std::pow(a[i], b[i]);
    }
}

void minimum_f32(const float* a, const float* b, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::minimum)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = std::isnan(a[i]) ? a[i] : (std::isnan(b[i]) ? b[i] : std::fmin(a[i], b[i]));
    }
}

void maximum_f32(const float* a, const float* b, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::maximum)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = std::isnan(a[i]) ? a[i] : (std::isnan(b[i]) ? b[i] : std::fmax(a[i], b[i]));
    }
}

void axpy_f32(float alpha, const float* x, const float* y, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::axpy)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = std::fma(alpha, x[i], y[i]);
    }
}

void bias_add_f32(const float* x, const float* bias, float* out, std::int64_t n,
                  std::int64_t features) {
    const std::int64_t rows = features == 0 ? 0 : n / features;
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::bias_add)))
    for (std::int64_t row = 0; row < rows; ++row) {
        for (std::int64_t j = 0; j < features; ++j) {
            out[row * features + j] = x[row * features + j] + bias[j];
        }
    }
}

void neg_f32(const float* x, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::neg)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = -x[i];
    }
}

void abs_f32(const float* x, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::abs)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = std::fabs(x[i]);
    }
}

void square_f32(const float* x, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::square)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = x[i] * x[i];
    }
}

void relu_f32(const float* x, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::relu)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = x[i] < 0.0f ? 0.0f : x[i];
    }
}

void leaky_relu_f32(const float* x, float* out, std::int64_t n, float negative_slope) {
    unary_elementwise<ElementwiseOp::leaky_relu>(x, out, n, [negative_slope](float value) {
        return value < 0.0f ? negative_slope * value : value;
    });
}

void gelu_f32(const float* x, float* out, std::int64_t n, bool approximate) {
    // Compute the CDF in double to retain the negative tail before rounding to F32.
    // sigmoid(2*u) is algebraically (1+tanh(u))/2 without negative-tail cancellation.
    if (approximate) {
        unary_elementwise<ElementwiseOp::gelu_tanh>(x, out, n, [](float value) {
            if (std::isinf(value)) {
                return value < 0.0f ? -0.0f : value;
            }
            const double v = value;
            const double u = 0.79788456080286535588 * v * (1.0 + 0.044715 * v * v);
            return static_cast<float>(v * stable_sigmoid(2.0 * u));
        });
    } else {
        unary_elementwise<ElementwiseOp::gelu>(x, out, n, [](float value) {
            if (std::isinf(value)) {
                return value < 0.0f ? -0.0f : value;
            }
            const double v = value;
            return static_cast<float>(0.5 * v * std::erfc(-v * 0.70710678118654752440));
        });
    }
}

void silu_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::silu>(x, out, n, [](float value) {
        if (std::isinf(value) && value < 0.0f) {
            return -0.0f;
        }
        // Keep the sigmoid tail in double until after multiplying by x.
        return static_cast<float>(static_cast<double>(value) * stable_sigmoid(value));
    });
}

void elu_f32(const float* x, float* out, std::int64_t n, float alpha) {
    unary_elementwise<ElementwiseOp::elu>(x, out, n, [alpha](float value) {
        return value < 0.0f ? alpha * std::expm1(value) : value;
    });
}

void softplus_f32(const float* x, float* out, std::int64_t n, float beta, float threshold) {
    unary_elementwise<ElementwiseOp::softplus>(x, out, n, [beta, threshold](float value) {
        const double scaled = static_cast<double>(beta) * value;
        if (scaled > threshold) {
            return value;
        }

        return static_cast<float>(
            (std::max(scaled, 0.0) + std::log1p(std::exp(-std::fabs(scaled)))) / beta);
    });
}

template <typename Function>
void activation_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n,
                             Function derivative) {
    MENSURFLOW_PARALLEL_FOR(if (n > parallel_work_threshold))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = derivative(x[i]) * gradient[i];
    }
}

void relu_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n) {
    activation_backward_f32(x, gradient, out, n,
                            [](float value) { return value > 0.0f ? 1.0f : 0.0f; });
}

void sigmoid_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n) {
    activation_backward_f32(x, gradient, out, n, [](float value) {
        const double sigmoid = stable_sigmoid(value);
        return static_cast<float>(sigmoid * (1.0 - sigmoid));
    });
}

void tanh_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n) {
    activation_backward_f32(x, gradient, out, n, [](float value) {
        const float tanh_value = std::tanh(value);
        return 1.0f - tanh_value * tanh_value;
    });
}

void gelu_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n,
                       bool approximate) {
    activation_backward_f32(x, gradient, out, n, [approximate](float value) {
        const double v = value;
        if (approximate) {
            const double u = 0.79788456080286535588 * v * (1.0 + 0.044715 * v * v);
            const double t = std::tanh(u);
            return static_cast<float>(
                0.5 * (1.0 + t) +
                0.5 * v * (1.0 - t * t) * 0.79788456080286535588 *
                    (1.0 + 3.0 * 0.044715 * v * v));
        }
        const double normal_pdf = 0.39894228040143267794 * std::exp(-0.5 * v * v);
        return static_cast<float>(0.5 * std::erfc(-v * 0.70710678118654752440) +
                                  v * normal_pdf);
    });
}

void silu_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n) {
    activation_backward_f32(x, gradient, out, n, [](float value) {
        const double sigmoid = stable_sigmoid(value);
        return static_cast<float>(sigmoid + value * sigmoid * (1.0 - sigmoid));
    });
}

// ---- derivatives that need exp (elu, softplus) ----------------------------------------------------
// An AVX2 loop over whole vectors (simd::exp_avx2) when the CPU has it, and the scalar twin
// (simd::exp_scalar, the same operations) for the last n % 8 elements and on other machines. Threads
// share fixed blocks of 4096 elements, so the vector / scalar split does not depend on the thread
// count either.
namespace {

constexpr std::int64_t exp_block = 1 << 12;

inline float elu_derivative(float v, float alpha) {
    return v <= 0.0f ? alpha * simd::exp_scalar(v) : 1.0f;
}

// The largest float x with (double)beta * x <= threshold, so that x > limit exactly when the forward
// pass (which tests beta * x > threshold in double) returns x itself.
float softplus_limit(float beta, float threshold) {
    const double t = threshold;
    float x = static_cast<float>(t / beta);
    while (static_cast<double>(beta) * x > t) {
        x = std::nextafter(x, -std::numeric_limits<float>::infinity());
    }
    while (static_cast<double>(beta) * std::nextafter(x, std::numeric_limits<float>::infinity()) <=
           t) {
        x = std::nextafter(x, std::numeric_limits<float>::infinity());
    }
    return x;
}

// sigmoid(beta * v) from z = exp(-|beta * v|), which cannot overflow; 1 on the linear branch.
inline float softplus_derivative(float v, float beta, float limit) {
    if (v > limit) {
        return 1.0f;
    }
    const float s = beta * v;
    const float z = simd::exp_scalar(-std::fabs(s));
    return s < 0.0f ? z / (1.0f + z) : 1.0f / (1.0f + z);
}

#ifdef MENSURFLOW_EXP_AVX2
// n is a multiple of 8.
MENSURFLOW_EXP_TARGET void elu_backward_avx2(const float* x, const float* g, float* out,
                                             std::int64_t n, float alpha) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 a = _mm256_set1_ps(alpha);
    for (std::int64_t i = 0; i < n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 negative = _mm256_cmp_ps(v, zero, _CMP_LE_OQ); // NaN: false
        const __m256 d = _mm256_blendv_ps(one, _mm256_mul_ps(a, simd::exp_avx2(v)), negative);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(d, _mm256_loadu_ps(g + i)));
    }
}

MENSURFLOW_EXP_TARGET void softplus_backward_avx2(const float* x, const float* g, float* out,
                                                  std::int64_t n, float beta, float limit) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 b = _mm256_set1_ps(beta);
    const __m256 lim = _mm256_set1_ps(limit);
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (std::int64_t i = 0; i < n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 s = _mm256_mul_ps(b, v);
        const __m256 z = simd::exp_avx2(_mm256_or_ps(s, sign)); // exp(-|s|)
        const __m256 denominator = _mm256_add_ps(one, z);
        const __m256 sigmoid =
            _mm256_blendv_ps(_mm256_div_ps(one, denominator), _mm256_div_ps(z, denominator),
                             _mm256_cmp_ps(s, zero, _CMP_LT_OQ));
        const __m256 d = _mm256_blendv_ps(sigmoid, one, _mm256_cmp_ps(v, lim, _CMP_GT_OQ));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(d, _mm256_loadu_ps(g + i)));
    }
}
#endif

// out[i] = scalar(x[i]) * g[i]; vector(lo, length) does the same for a stretch of whole vectors.
template <class Scalar, class Vector>
void exp_derivative_loop(const float* x, const float* g, float* out, std::int64_t n, Scalar scalar,
                         Vector vector) {
    const bool avx2 = simd::exp_avx2_available();
    const std::int64_t whole = n / 8 * 8;
    const std::int64_t blocks = (whole + exp_block - 1) / exp_block;
    MENSURFLOW_PARALLEL_FOR(if (n > parallel_work_threshold))
    for (std::int64_t block = 0; block < blocks; ++block) {
        const std::int64_t lo = block * exp_block;
        const std::int64_t length = std::min(exp_block, whole - lo);
        if (avx2) {
            vector(lo, length);
        } else {
            for (std::int64_t i = lo; i < lo + length; ++i) {
                out[i] = scalar(x[i]) * g[i];
            }
        }
    }
    for (std::int64_t i = whole; i < n; ++i) {
        out[i] = scalar(x[i]) * g[i];
    }
}

} // namespace

void leaky_relu_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n,
                             float negative_slope) {
    // A select instead of a derivative times the gradient (the same bits: 1 * g is g), which the
    // compiler turns into a vector blend; the multiply-by-derivative form stayed scalar.
    MENSURFLOW_PARALLEL_FOR(if (n > parallel_work_threshold))
    for (std::int64_t i = 0; i < n; ++i) {
        const float g = gradient[i];
        out[i] = x[i] > 0.0f ? g : g * negative_slope;
    }
}

void elu_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n,
                      float alpha) {
    exp_derivative_loop(
        x, gradient, out, n, [alpha](float value) { return elu_derivative(value, alpha); },
        [&](std::int64_t lo, std::int64_t length) {
#ifdef MENSURFLOW_EXP_AVX2
            elu_backward_avx2(x + lo, gradient + lo, out + lo, length, alpha);
#else
            (void)lo;
            (void)length;
#endif
        });
}

void softplus_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n,
                           float beta, float threshold) {
    const float limit = softplus_limit(beta, threshold);
    exp_derivative_loop(
        x, gradient, out, n,
        [beta, limit](float value) { return softplus_derivative(value, beta, limit); },
        [&](std::int64_t lo, std::int64_t length) {
#ifdef MENSURFLOW_EXP_AVX2
            softplus_backward_avx2(x + lo, gradient + lo, out + lo, length, beta, limit);
#else
            (void)lo;
            (void)length;
#endif
        });
}

void sqrt_f32(const float* x, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::sqrt)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = std::sqrt(x[i]);
    }
}

void exp_f32(const float* x, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::exp)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = std::exp(x[i]);
    }
}

void sigmoid_f32(const float* x, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::sigmoid)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = x[i] >= 0.0f ? 1.0f / (1.0f + std::exp(-x[i]))
                              : std::exp(x[i]) / (1.0f + std::exp(x[i]));
    }
}

void log_f32(const float* x, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::log)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = std::log(x[i]);
    }
}

void rsqrt_f32(const float* x, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::rsqrt)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = 1.0f / std::sqrt(x[i]);
    }
}

void tanh_f32(const float* x, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::tanh)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = std::tanh(x[i]);
    }
}

void sin_f32(const float* x, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::sin)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = std::sin(x[i]);
    }
}

void cos_f32(const float* x, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::cos)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = std::cos(x[i]);
    }
}

void reciprocal_f32(const float* x, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::reciprocal)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = 1.0f / x[i];
    }
}

void clamp_f32(const float* x, float* out, std::int64_t n, float lower, float upper) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::clamp)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = std::isnan(x[i]) ? x[i] : std::fmin(std::fmax(x[i], lower), upper);
    }
}

void erf_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::erf>(x, out, n, [](float v) { return std::erf(v); });
}

void floor_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::floor>(x, out, n, [](float v) { return std::floor(v); });
}

void ceil_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::ceil>(x, out, n, [](float v) { return std::ceil(v); });
}

void round_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::round>(x, out, n, [](float v) { return round_even(v); });
}

void trunc_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::trunc>(x, out, n, [](float v) { return std::trunc(v); });
}

void sign_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::sign>(x, out, n, [](float v) { return static_cast<float>((v > 0.0f) - (v < 0.0f)); });
}

void log1p_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::log1p>(x, out, n, [](float v) { return std::log1p(v); });
}

void expm1_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::expm1>(x, out, n, [](float v) { return std::expm1(v); });
}

void log2_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::log2>(x, out, n, [](float v) { return std::log2(v); });
}

void log10_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::log10>(x, out, n, [](float v) { return std::log10(v); });
}

void tan_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::tan>(x, out, n, [](float v) { return std::tan(v); });
}

void sinh_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::sinh>(x, out, n, [](float v) { return std::sinh(v); });
}

void cosh_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::cosh>(x, out, n, [](float v) { return std::cosh(v); });
}

void asin_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::asin>(x, out, n, [](float v) { return std::asin(v); });
}

void acos_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::acos>(x, out, n, [](float v) { return std::acos(v); });
}

void atan_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::atan>(x, out, n, [](float v) { return std::atan(v); });
}

void asinh_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::asinh>(x, out, n, [](float v) { return std::asinh(v); });
}

void acosh_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::acosh>(x, out, n, [](float v) { return std::acosh(v); });
}

void atanh_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::atanh>(x, out, n, [](float v) { return std::atanh(v); });
}

void hardswish_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::hardswish>(x, out, n, [](float v) { return v * (std::clamp(v + 3.0f, 0.0f, 6.0f) / 6.0f); });
}

void hardsigmoid_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::hardsigmoid>(x, out, n, [](float v) { return std::clamp(v + 3.0f, 0.0f, 6.0f) / 6.0f; });
}

void relu6_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::relu6>(x, out, n, [](float v) { return std::clamp(v, 0.0f, 6.0f); });
}

void selu_f32(const float* x, float* out, std::int64_t n) {
    // static: MSVC (C3493) does not let a capture-less lambda read a local constexpr.
    static constexpr float scale = 1.0507009873554805f;
    static constexpr float alpha = 1.6732632423543772f;
    unary_elementwise<ElementwiseOp::selu>(x, out, n, [](float value) {
        return value < 0.0f ? (scale * alpha) * std::expm1(value) : scale * value;
    });
}

void celu_f32(const float* x, float* out, std::int64_t n, float alpha) {
    unary_elementwise<ElementwiseOp::celu>(x, out, n, [alpha](float value) {
        return value < 0.0f ? alpha * std::expm1(value / alpha) : value;
    });
}

void mish_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::mish>(x, out, n, [](float value) {
        const float softplus = value > 20.0f ? value : std::log1p(std::exp(value));
        return value * std::tanh(softplus);
    });
}

void softsign_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::softsign>(x, out, n, [](float value) {
        return value / (1.0f + std::abs(value));
    });
}

void hardshrink_f32(const float* x, float* out, std::int64_t n, float lambda) {
    unary_elementwise<ElementwiseOp::hardshrink>(x, out, n, [lambda](float value) {
        return std::abs(value) <= lambda ? 0.0f : value;
    });
}

void softshrink_f32(const float* x, float* out, std::int64_t n, float lambda) {
    unary_elementwise<ElementwiseOp::softshrink>(x, out, n, [lambda](float value) {
        return std::abs(value) <= lambda ? 0.0f : value - std::copysign(lambda, value);
    });
}

void thresholded_relu_f32(const float* x, float* out, std::int64_t n, float threshold) {
    unary_elementwise<ElementwiseOp::thresholded_relu>(x, out, n, [threshold](float value) {
        return value <= threshold ? 0.0f : value;
    });
}

void bitwise_and_i32(const std::int32_t* a, const std::int32_t* b, std::int32_t* out,
                     std::int64_t n) {
    binary_elementwise<ElementwiseOp::bitwise_and>(a, b, out, n,
        [](std::int32_t x, std::int32_t y) { return x & y; });
}

void bitwise_or_i32(const std::int32_t* a, const std::int32_t* b, std::int32_t* out,
                    std::int64_t n) {
    binary_elementwise<ElementwiseOp::bitwise_or>(a, b, out, n,
        [](std::int32_t x, std::int32_t y) { return x | y; });
}

void bitwise_xor_i32(const std::int32_t* a, const std::int32_t* b, std::int32_t* out,
                     std::int64_t n) {
    binary_elementwise<ElementwiseOp::bitwise_xor>(a, b, out, n,
        [](std::int32_t x, std::int32_t y) { return x ^ y; });
}

void bitwise_not_i32(const std::int32_t* x, std::int32_t* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::bitwise_not>(x, out, n,
        [](std::int32_t value) { return ~value; });
}

void shift_left_i32(const std::int32_t* a, const std::int32_t* b, std::int32_t* out,
                    std::int64_t n) {
    binary_elementwise<ElementwiseOp::shift_left>(a, b, out, n,
        [](std::int32_t x, std::int32_t y) { return shift_left_value(x, y); });
}

void shift_right_i32(const std::int32_t* a, const std::int32_t* b, std::int32_t* out,
                     std::int64_t n) {
    binary_elementwise<ElementwiseOp::shift_right>(a, b, out, n,
        [](std::int32_t x, std::int32_t y) { return shift_right_value(x, y); });
}

void bitwise_and_i64(const std::int64_t* a, const std::int64_t* b, std::int64_t* out,
                     std::int64_t n) {
    binary_elementwise<ElementwiseOp::bitwise_and>(a, b, out, n,
        [](std::int64_t x, std::int64_t y) { return x & y; });
}

void bitwise_or_i64(const std::int64_t* a, const std::int64_t* b, std::int64_t* out,
                    std::int64_t n) {
    binary_elementwise<ElementwiseOp::bitwise_or>(a, b, out, n,
        [](std::int64_t x, std::int64_t y) { return x | y; });
}

void bitwise_xor_i64(const std::int64_t* a, const std::int64_t* b, std::int64_t* out,
                     std::int64_t n) {
    binary_elementwise<ElementwiseOp::bitwise_xor>(a, b, out, n,
        [](std::int64_t x, std::int64_t y) { return x ^ y; });
}

void bitwise_not_i64(const std::int64_t* x, std::int64_t* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::bitwise_not>(x, out, n,
        [](std::int64_t value) { return ~value; });
}

void shift_left_i64(const std::int64_t* a, const std::int64_t* b, std::int64_t* out,
                    std::int64_t n) {
    binary_elementwise<ElementwiseOp::shift_left>(a, b, out, n,
        [](std::int64_t x, std::int64_t y) { return shift_left_value(x, y); });
}

void shift_right_i64(const std::int64_t* a, const std::int64_t* b, std::int64_t* out,
                     std::int64_t n) {
    binary_elementwise<ElementwiseOp::shift_right>(a, b, out, n,
        [](std::int64_t x, std::int64_t y) { return shift_right_value(x, y); });
}

void bitwise_and_bool(const std::uint8_t* a, const std::uint8_t* b, std::uint8_t* out,
                      std::int64_t n) {
    binary_elementwise<ElementwiseOp::bitwise_and>(a, b, out, n,
        [](std::uint8_t x, std::uint8_t y) { return x != 0 && y != 0; });
}

void bitwise_or_bool(const std::uint8_t* a, const std::uint8_t* b, std::uint8_t* out,
                     std::int64_t n) {
    binary_elementwise<ElementwiseOp::bitwise_or>(a, b, out, n,
        [](std::uint8_t x, std::uint8_t y) { return x != 0 || y != 0; });
}

void bitwise_xor_bool(const std::uint8_t* a, const std::uint8_t* b, std::uint8_t* out,
                      std::int64_t n) {
    binary_elementwise<ElementwiseOp::bitwise_xor>(a, b, out, n,
        [](std::uint8_t x, std::uint8_t y) { return (x != 0) != (y != 0); });
}

void bitwise_not_bool(const std::uint8_t* x, std::uint8_t* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::bitwise_not>(x, out, n,
        [](std::uint8_t value) { return !value; });
}

void squared_relu_f32(const float* x, float* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::squared_relu>(x, out, n, [](float v) { return v < 0.0f ? 0.0f : v * v; });
}

void atan2_f32(const float* a, const float* b, float* out, std::int64_t n) {
    binary_elementwise<ElementwiseOp::atan2>(a, b, out, n,
        [](float x, float y) { return std::atan2(x, y); });
}

void remainder_f32(const float* a, const float* b, float* out, std::int64_t n) {
    binary_elementwise<ElementwiseOp::remainder>(a, b, out, n,
        [](float x, float y) { return python_remainder(x, y); });
}

void fmod_f32(const float* a, const float* b, float* out, std::int64_t n) {
    binary_elementwise<ElementwiseOp::fmod>(a, b, out, n,
        [](float x, float y) { return std::fmod(x, y); });
}

void floor_div_f32(const float* a, const float* b, float* out, std::int64_t n) {
    binary_elementwise<ElementwiseOp::floor_div>(a, b, out, n,
        [](float x, float y) { return floor_quotient(x, y); });
}

void isnan_f32(const float* x, std::uint8_t* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::isnan>(x, out, n, [](float v) { return std::isnan(v); });
}

void isinf_f32(const float* x, std::uint8_t* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::isinf>(x, out, n, [](float v) { return std::isinf(v); });
}

void logical_and_bool(const std::uint8_t* a, const std::uint8_t* b,
                       std::uint8_t* out, std::int64_t n) {
    binary_elementwise<ElementwiseOp::logical_and>(a, b, out, n,
        [](std::uint8_t x, std::uint8_t y) { return x != 0 && y != 0; });
}

void logical_or_bool(const std::uint8_t* a, const std::uint8_t* b,
                       std::uint8_t* out, std::int64_t n) {
    binary_elementwise<ElementwiseOp::logical_or>(a, b, out, n,
        [](std::uint8_t x, std::uint8_t y) { return x != 0 || y != 0; });
}

void logical_xor_bool(const std::uint8_t* a, const std::uint8_t* b,
                       std::uint8_t* out, std::int64_t n) {
    binary_elementwise<ElementwiseOp::logical_xor>(a, b, out, n,
        [](std::uint8_t x, std::uint8_t y) { return (x != 0) != (y != 0); });
}

void logical_not_bool(const std::uint8_t* x, std::uint8_t* out, std::int64_t n) {
    unary_elementwise<ElementwiseOp::logical_not>(x, out, n, [](std::uint8_t v) { return v == 0; });
}

void eq_i64(const std::int64_t* a, const std::int64_t* b, std::uint8_t* out, std::int64_t n) {
    binary_elementwise<ElementwiseOp::eq>(a, b, out, n,
        [](std::int64_t x, std::int64_t y) { return x == y; });
}

void hardtanh_f32(const float* x, float* out, std::int64_t n, float lower, float upper) {
    unary_elementwise<ElementwiseOp::hardtanh>(x, out, n,
        [lower, upper](float v) { return std::clamp(v, lower, upper); });
}

void prelu_f32(const float* x, const float* weight, float* out, std::int64_t n,
               std::int64_t channels, std::int64_t inner) {
    if (n == 0) {
        return;
    }
    if (channels == 1) {
        const float slope = weight[0];
        unary_elementwise<ElementwiseOp::prelu>(x, out, n,
            [slope](float v) { return v > 0.0f ? v : v * slope; });
        return;
    }
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::prelu)))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = x[i] > 0.0f ? x[i] : x[i] * weight[(i / inner) % channels];
    }
}

void add_n_f32(const float* const* inputs, std::size_t count, float* out, std::int64_t n) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(ElementwiseOp::add_n)))
    for (std::int64_t i = 0; i < n; ++i) {
        float value = inputs[0][i];
        for (std::size_t j = 1; j < count; ++j) {
            value += inputs[j][i];
        }
        out[i] = value;
    }
}

namespace {

template <ElementwiseOp Op>
void search_sorted(const float* values, const float* boundaries, std::int64_t* out,
                   std::int64_t n, std::int64_t boundary_width, std::int64_t value_width,
                   bool right) {
    MENSURFLOW_PARALLEL_FOR(if (n > elementwise_parallel_cutoff(Op)))
    for (std::int64_t i = 0; i < n; ++i) {
        if (boundary_width == 0 || std::isnan(values[i])) {
            out[i] = boundary_width;
            continue;
        }
        const float* begin = boundaries;
        if (value_width != 0) {
            begin += (i / value_width) * boundary_width;
        }
        const float* end = begin + boundary_width;
        const float* position = right ? std::upper_bound(begin, end, values[i])
                                      : std::lower_bound(begin, end, values[i]);
        out[i] = position - begin;
    }
}

} // namespace

void bucketize_f32(const float* values, const float* boundaries, std::int64_t* out,
                   std::int64_t n, std::int64_t boundary_width, bool right) {
    search_sorted<ElementwiseOp::bucketize>(values, boundaries, out, n, boundary_width, 0, right);
}

void searchsorted_f32(const float* values, const float* boundaries, std::int64_t* out,
                      std::int64_t n, std::int64_t boundary_width, std::int64_t value_width,
                      bool right) {
    search_sorted<ElementwiseOp::searchsorted>(values, boundaries, out, n, boundary_width,
                                               value_width, right);
}

} // namespace mensurflow::cpu
