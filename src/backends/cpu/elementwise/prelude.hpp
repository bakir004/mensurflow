// The mf_* functions of the elementwise table (src/ops/elementwise/table.def) for the CPU. The math is the
// C++ standard library's on f32; the arithmetic is templated, so N and I ops also run on i32 and i64.
// Integer division by zero gives 0 and INT_MIN / -1 gives INT_MIN (both are undefined in C++), so no input
// can crash a kernel.
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace mensurflow::cpu_prelude {

template <class T>
constexpr bool is_float = std::is_floating_point_v<T>;

inline float mf_sqrt(float x) { return std::sqrt(x); }
inline float mf_exp(float x) { return std::exp(x); }
inline float mf_expm1(float x) { return std::expm1(x); }
inline float mf_log(float x) { return std::log(x); }
inline float mf_log1p(float x) { return std::log1p(x); }
inline float mf_log2(float x) { return std::log2(x); }
inline float mf_log10(float x) { return std::log10(x); }
inline float mf_sin(float x) { return std::sin(x); }
inline float mf_cos(float x) { return std::cos(x); }
inline float mf_tan(float x) { return std::tan(x); }
inline float mf_asin(float x) { return std::asin(x); }
inline float mf_acos(float x) { return std::acos(x); }
inline float mf_atan(float x) { return std::atan(x); }
inline float mf_sinh(float x) { return std::sinh(x); }
inline float mf_cosh(float x) { return std::cosh(x); }
inline float mf_tanh(float x) { return std::tanh(x); }
inline float mf_asinh(float x) { return std::asinh(x); }
inline float mf_acosh(float x) { return std::acosh(x); }
inline float mf_atanh(float x) { return std::atanh(x); }
inline float mf_erf(float x) { return std::erf(x); }
inline float mf_floor(float x) { return std::floor(x); }
inline float mf_ceil(float x) { return std::ceil(x); }
inline float mf_trunc(float x) { return std::trunc(x); }
inline float mf_rint(float x) { return std::nearbyint(x); } // ties to even in the default rounding mode
inline float mf_pow(float x, float y) { return std::pow(x, y); }
inline float mf_atan2(float y, float x) { return std::atan2(y, x); }
inline bool mf_isnan(float x) { return std::isnan(x); }
inline bool mf_isinf(float x) { return std::isinf(x); }
inline float mf_finite_or_zero(float x) { return std::isfinite(x) ? x : 0.0f; }

// The logistic function without overflow: exp of a non-positive number only.
inline float mf_sigmoid(float x) {
    if (x >= 0) {
        return 1.0f / (1.0f + std::exp(-x));
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

template <class T>
T mf_abs(T x) {
    if constexpr (is_float<T>) {
        return std::fabs(x);
    } else {
        return x < 0 ? T(-x) : x;
    }
}

template <class T>
T mf_div(T x, T y) {
    if constexpr (is_float<T>) {
        return x / y;
    } else {
        if (y == 0) {
            return 0;
        }
        return y == -1 ? T(-x) : T(x / y); // -INT_MIN wraps to INT_MIN instead of trapping
    }
}

// maximum and minimum propagate NaN, as torch.maximum.
template <class T>
T mf_maximum(T x, T y) {
    if constexpr (is_float<T>) {
        if (std::isnan(x) || std::isnan(y)) {
            return std::numeric_limits<T>::quiet_NaN();
        }
    }
    return x > y ? x : y;
}

template <class T>
T mf_minimum(T x, T y) {
    if constexpr (is_float<T>) {
        if (std::isnan(x) || std::isnan(y)) {
            return std::numeric_limits<T>::quiet_NaN();
        }
    }
    return x < y ? x : y;
}

// C's remainder: the sign of the dividend.
template <class T>
T mf_fmod(T x, T y) {
    if constexpr (is_float<T>) {
        return std::fmod(x, y);
    } else {
        return y == 0 || y == -1 ? T(0) : T(x % y);
    }
}

// Python's remainder: the sign of the divisor.
template <class T>
T mf_remainder(T x, T y) {
    const T r = mf_fmod(x, y);
    return r != 0 && ((r < 0) != (y < 0)) ? T(r + y) : r;
}

// The quotient rounded toward negative infinity.
template <class T>
T mf_floor_div(T x, T y) {
    if constexpr (is_float<T>) {
        return std::floor(x / y);
    } else {
        const T q = mf_div(x, y);
        return y != 0 && mf_fmod(x, y) != 0 && ((x < 0) != (y < 0)) ? T(q - 1) : q;
    }
}

// Shifts by a count outside [0, width) give 0 to the left and the sign to the right.
template <class T>
T mf_shift_left(T x, T count) {
    if (count < 0 || count >= T(8 * sizeof(T))) {
        return 0;
    }
    return T(std::make_unsigned_t<T>(x) << count);
}

template <class T>
T mf_shift_right(T x, T count) {
    if (count < 0 || count >= T(8 * sizeof(T))) {
        return x < 0 ? T(-1) : T(0);
    }
    return T(x >> count);
}

} // namespace mensurflow::cpu_prelude
