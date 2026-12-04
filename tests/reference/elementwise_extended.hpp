#pragma once

#include <cmath>
#include <cstdint>

namespace reference::elementwise_extended {

inline double erf(double x) { return std::erf(x); }
inline double floor(double x) { return std::floor(x); }
inline double ceil(double x) { return std::ceil(x); }
inline double round(double x) { return std::nearbyint(x); }
inline double trunc(double x) { return std::trunc(x); }
inline double sign(double x) { return x < 0 ? -1.0 : (x > 0 ? 1.0 : 0.0); }
inline double log1p(double x) { return std::log1p(x); }
inline double expm1(double x) { return std::expm1(x); }
inline double log2(double x) { return std::log(x) / std::log(2.0); }
inline double log10(double x) { return std::log(x) / std::log(10.0); }
inline double tan(double x) { return std::tan(x); }
inline double sinh(double x) { return std::sinh(x); }
inline double cosh(double x) { return std::cosh(x); }
inline double asin(double x) { return std::asin(x); }
inline double acos(double x) { return std::acos(x); }
inline double atan(double x) { return std::atan(x); }
inline double asinh(double x) { return std::asinh(x); }
inline double acosh(double x) { return std::acosh(x); }
inline double atanh(double x) { return std::atanh(x); }
inline double hardswish(double x) { return x < -3 ? x * 0.0 : (x > 3 ? x : x * (x + 3.0) / 6.0); }
inline double hardsigmoid(double x) { return x < -3 ? 0.0 : (x > 3 ? 1.0 : (x + 3.0) / 6.0); }
inline double relu6(double x) { return x < 0 ? 0.0 : (x > 6 ? 6.0 : x); }
inline double squared_relu(double x) { return x < 0 ? 0.0 : x * x; }
inline double selu(double x) {
    return 1.0507009873554805 * (x < 0 ? 1.6732632423543772 * std::expm1(x) : x);
}
inline double celu(double x, double alpha) {
    return x < 0 ? alpha * std::expm1(x / alpha) : x;
}
inline double mish(double x) {
    return x * std::tanh(std::log1p(std::exp(x)));
}
inline double softsign(double x) { return x / (1 + std::abs(x)); }
inline double hardshrink(double x, double lambda) {
    return -lambda <= x && x <= lambda ? 0.0 : x;
}
inline double softshrink(double x, double lambda) {
    if (std::isnan(x)) {
        return x;
    }
    return x > lambda ? x - lambda : (x < -lambda ? x + lambda : 0.0);
}
inline double thresholded_relu(double x, double threshold) {
    return x <= threshold ? 0.0 : x;
}
inline double atan2(double y, double x) { return std::atan2(y, x); }
inline double fmod(double x, double y) { return std::fmod(x, y); }
inline double floor_div(double x, double y) { return std::floor(x / y); }
inline double remainder(double x, double y) {
    const double value = x - floor_div(x, y) * y;
    return value == 0.0 ? std::copysign(0.0, x) : value;
}

inline std::int64_t insertion(float value, const float* boundaries, std::int64_t n, bool right) {
    for (std::int64_t i = 0; i < n; ++i) {
        if (right ? value < boundaries[i] : value <= boundaries[i]) {
            return i;
        }
    }
    return n;
}

} // namespace reference::elementwise_extended
