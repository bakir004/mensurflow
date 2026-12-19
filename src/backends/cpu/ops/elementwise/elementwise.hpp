// CPU elementwise kernels over contiguous float32 buffers. Each is one loop marked with
// MENSURFLOW_PARALLEL_FOR: with OpenMP, inputs larger than the operation's cutoff are split across
// threads; without OpenMP, or for small inputs, the loop runs on the calling thread. Every element
// is computed the same way either way, so results do not depend on the thread count.
//
// Callers (src/ops) have already validated shapes, so kernels do no checking of their own: n is
// non-negative and pointers are valid whenever n > 0. out may be the same buffer as an input
// (in place), but must not partially overlap one.
#pragma once

#include <cstddef>
#include <cstdint>

namespace mensurflow::cpu {

// F32 comparisons write canonical Bool bytes (0 or 1). Output must not overlap either input.
void eq_f32(const float* a, const float* b, std::uint8_t* out, std::int64_t n);
void ne_f32(const float* a, const float* b, std::uint8_t* out, std::int64_t n);
void lt_f32(const float* a, const float* b, std::uint8_t* out, std::int64_t n);
void le_f32(const float* a, const float* b, std::uint8_t* out, std::int64_t n);
void gt_f32(const float* a, const float* b, std::uint8_t* out, std::int64_t n);
void ge_f32(const float* a, const float* b, std::uint8_t* out, std::int64_t n);

// Nonzero condition selects x, zero selects y. out may equal x or y exactly, but must not
// overlap condition or partially overlap a value input. Selected bits are copied unchanged.
void where_f32(const std::uint8_t* condition, const float* x, const float* y, float* out,
               std::int64_t n);

// Binary operations: out[i] = f(a[i], b[i]).

// out[i] = a[i] + b[i]
void add_f32(const float* a, const float* b, float* out, std::int64_t n);

// out[i] = a[i] - b[i]
void sub_f32(const float* a, const float* b, float* out, std::int64_t n);

// out[i] = a[i] * b[i]
void mul_f32(const float* a, const float* b, float* out, std::int64_t n);

// out[i] = a[i] / b[i] (IEEE 754: x / 0 is inf or NaN)
void div_f32(const float* a, const float* b, float* out, std::int64_t n);

// out[i] = a[i] raised to b[i]
void pow_f32(const float* a, const float* b, float* out, std::int64_t n);

// out[i] = min(a[i], b[i]); a NaN in either input propagates
void minimum_f32(const float* a, const float* b, float* out, std::int64_t n);

// out[i] = max(a[i], b[i]); a NaN in either input propagates
void maximum_f32(const float* a, const float* b, float* out, std::int64_t n);

// out[i] = alpha * x[i] + y[i] with one rounding (std::fma).
void axpy_f32(float alpha, const float* x, const float* y, float* out, std::int64_t n);

// Adds bias[features] to every row of x[n / features, features]. out may be x but must not
// overlap bias. features may be 0 only when n is 0.
void bias_add_f32(const float* x, const float* bias, float* out, std::int64_t n,
                  std::int64_t features);

// Unary operations: out[i] = f(x[i]).

// out[i] = -x[i]; flips only the sign bit
void neg_f32(const float* x, float* out, std::int64_t n);

// out[i] = |x[i]|; clears only the sign bit, including for zeros and NaNs
void abs_f32(const float* x, float* out, std::int64_t n);

// out[i] = x[i] * x[i]
void square_f32(const float* x, float* out, std::int64_t n);

// out[i] = x[i] < 0 ? 0 : x[i]; preserves NaNs and signed zeros
void relu_f32(const float* x, float* out, std::int64_t n);

// out[i] = x[i] < 0 ? negative_slope * x[i] : x[i]; preserves NaNs and signed zeros
void leaky_relu_f32(const float* x, float* out, std::int64_t n, float negative_slope);

// GELU (Gaussian CDF or tanh approximation) and SiLU use their limits at infinity.
void gelu_f32(const float* x, float* out, std::int64_t n, bool approximate = false);
void silu_f32(const float* x, float* out, std::int64_t n);

// Negative values become alpha * expm1(x).
void elu_f32(const float* x, float* out, std::int64_t n, float alpha);

// Stable softplus; caller validates positive finite beta and finite threshold.
void softplus_f32(const float* x, float* out, std::int64_t n, float beta, float threshold);

void relu_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n);
void sigmoid_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n);
void tanh_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n);
void gelu_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n,
                       bool approximate);
void silu_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n);
// PyTorch's derivatives, including at the kinks and for NaN inputs:
//   leaky_relu  x > 0 ? 1 : negative_slope (0 and NaN take the slope)
//   elu         x <= 0 ? alpha * exp(x) : 1 (0 takes alpha, NaN takes 1)
//   softplus    beta * x > threshold ? 1 : sigmoid(beta * x) (NaN stays NaN)
void leaky_relu_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n,
                             float negative_slope);
void elu_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n,
                      float alpha);
void softplus_backward_f32(const float* x, const float* gradient, float* out, std::int64_t n,
                           float beta, float threshold);

// out[i] = sqrt(x[i]); negatives give NaN
void sqrt_f32(const float* x, float* out, std::int64_t n);

// out[i] = exp(x[i])
void exp_f32(const float* x, float* out, std::int64_t n);

// out[i] = 1 / (1 + exp(-x[i])), computed without overflow for either sign
void sigmoid_f32(const float* x, float* out, std::int64_t n);

// out[i] = natural logarithm
void log_f32(const float* x, float* out, std::int64_t n);

// out[i] = 1 / sqrt(x[i])
void rsqrt_f32(const float* x, float* out, std::int64_t n);

// out[i] = tanh(x[i])
void tanh_f32(const float* x, float* out, std::int64_t n);

// out[i] = sin(x[i])
void sin_f32(const float* x, float* out, std::int64_t n);

// out[i] = cos(x[i])
void cos_f32(const float* x, float* out, std::int64_t n);

// out[i] = 1 / x[i]
void reciprocal_f32(const float* x, float* out, std::int64_t n);

// out[i] = x[i] limited to [lower, upper]; NaNs pass through.
void clamp_f32(const float* x, float* out, std::int64_t n, float lower, float upper);

void erf_f32(const float* x, float* out, std::int64_t n);
void floor_f32(const float* x, float* out, std::int64_t n);
void ceil_f32(const float* x, float* out, std::int64_t n);
void round_f32(const float* x, float* out, std::int64_t n);
void trunc_f32(const float* x, float* out, std::int64_t n);
void sign_f32(const float* x, float* out, std::int64_t n);
void log1p_f32(const float* x, float* out, std::int64_t n);
void expm1_f32(const float* x, float* out, std::int64_t n);
void log2_f32(const float* x, float* out, std::int64_t n);
void log10_f32(const float* x, float* out, std::int64_t n);
void tan_f32(const float* x, float* out, std::int64_t n);
void sinh_f32(const float* x, float* out, std::int64_t n);
void cosh_f32(const float* x, float* out, std::int64_t n);
void asin_f32(const float* x, float* out, std::int64_t n);
void acos_f32(const float* x, float* out, std::int64_t n);
void atan_f32(const float* x, float* out, std::int64_t n);
void asinh_f32(const float* x, float* out, std::int64_t n);
void acosh_f32(const float* x, float* out, std::int64_t n);
void atanh_f32(const float* x, float* out, std::int64_t n);
void hardswish_f32(const float* x, float* out, std::int64_t n);
void hardsigmoid_f32(const float* x, float* out, std::int64_t n);
void relu6_f32(const float* x, float* out, std::int64_t n);
void squared_relu_f32(const float* x, float* out, std::int64_t n);

void selu_f32(const float* x, float* out, std::int64_t n);
void celu_f32(const float* x, float* out, std::int64_t n, float alpha);
void mish_f32(const float* x, float* out, std::int64_t n);
void softsign_f32(const float* x, float* out, std::int64_t n);
void hardshrink_f32(const float* x, float* out, std::int64_t n, float lambda);
void softshrink_f32(const float* x, float* out, std::int64_t n, float lambda);
void thresholded_relu_f32(const float* x, float* out, std::int64_t n, float threshold);

void bitwise_and_i32(const std::int32_t* a, const std::int32_t* b, std::int32_t* out,
                     std::int64_t n);
void bitwise_or_i32(const std::int32_t* a, const std::int32_t* b, std::int32_t* out,
                    std::int64_t n);
void bitwise_xor_i32(const std::int32_t* a, const std::int32_t* b, std::int32_t* out,
                     std::int64_t n);
void bitwise_not_i32(const std::int32_t* x, std::int32_t* out, std::int64_t n);
void shift_left_i32(const std::int32_t* a, const std::int32_t* b, std::int32_t* out,
                    std::int64_t n);
void shift_right_i32(const std::int32_t* a, const std::int32_t* b, std::int32_t* out,
                     std::int64_t n);

void bitwise_and_i64(const std::int64_t* a, const std::int64_t* b, std::int64_t* out,
                     std::int64_t n);
void bitwise_or_i64(const std::int64_t* a, const std::int64_t* b, std::int64_t* out,
                    std::int64_t n);
void bitwise_xor_i64(const std::int64_t* a, const std::int64_t* b, std::int64_t* out,
                     std::int64_t n);
void bitwise_not_i64(const std::int64_t* x, std::int64_t* out, std::int64_t n);
void shift_left_i64(const std::int64_t* a, const std::int64_t* b, std::int64_t* out,
                    std::int64_t n);
void shift_right_i64(const std::int64_t* a, const std::int64_t* b, std::int64_t* out,
                     std::int64_t n);

void bitwise_and_bool(const std::uint8_t* a, const std::uint8_t* b, std::uint8_t* out,
                      std::int64_t n);
void bitwise_or_bool(const std::uint8_t* a, const std::uint8_t* b, std::uint8_t* out,
                     std::int64_t n);
void bitwise_xor_bool(const std::uint8_t* a, const std::uint8_t* b, std::uint8_t* out,
                      std::int64_t n);
void bitwise_not_bool(const std::uint8_t* x, std::uint8_t* out, std::int64_t n);
void atan2_f32(const float* a, const float* b, float* out, std::int64_t n);
void remainder_f32(const float* a, const float* b, float* out, std::int64_t n);
void fmod_f32(const float* a, const float* b, float* out, std::int64_t n);
void floor_div_f32(const float* a, const float* b, float* out, std::int64_t n);
void isnan_f32(const float* x, std::uint8_t* out, std::int64_t n);
void isinf_f32(const float* x, std::uint8_t* out, std::int64_t n);
void logical_and_bool(const std::uint8_t* a, const std::uint8_t* b,
                       std::uint8_t* out, std::int64_t n);
void logical_or_bool(const std::uint8_t* a, const std::uint8_t* b,
                       std::uint8_t* out, std::int64_t n);
void logical_xor_bool(const std::uint8_t* a, const std::uint8_t* b,
                       std::uint8_t* out, std::int64_t n);
void logical_not_bool(const std::uint8_t* x,
                       std::uint8_t* out, std::int64_t n);
void eq_i64(const std::int64_t* a, const std::int64_t* b, std::uint8_t* out, std::int64_t n);
void hardtanh_f32(const float* x, float* out, std::int64_t n, float lower, float upper);
void prelu_f32(const float* x, const float* weight, float* out, std::int64_t n,
               std::int64_t channels, std::int64_t inner);
void add_n_f32(const float* const* inputs, std::size_t count, float* out, std::int64_t n);
void bucketize_f32(const float* values, const float* boundaries, std::int64_t* out,
                   std::int64_t n, std::int64_t boundary_width, bool right);
void searchsorted_f32(const float* values, const float* boundaries, std::int64_t* out,
                      std::int64_t n, std::int64_t boundary_width, std::int64_t value_width,
                      bool right);

} // namespace mensurflow::cpu
