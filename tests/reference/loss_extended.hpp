#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace reference::loss_extended {

inline double huber(double x, double target, double delta) {
    const double e = std::abs(x - target);
    const double k = std::min(e, delta);
    return k * (e - k / 2.0);
}

inline double smooth_l1(double x, double target, double beta) {
    return beta == 0.0 ? std::abs(x - target) : huber(x, target, beta) / beta;
}

inline double kl_div(double x, double target, bool log_target) {
    const double probability = log_target ? std::exp(target) : target;
    if (log_target) {
        return probability * (target - x);
    }
    return (probability == 0.0 ? 0.0 : probability * std::log(probability)) - probability * x;
}

inline double cross_entropy(const std::vector<float>& row, std::int64_t label, double smoothing) {
    const double maximum = *std::max_element(row.begin(), row.end());
    double total = 0.0;
    for (double value : row) {
        total += std::exp(value - maximum);
    }
    double result = 0.0;
    for (std::size_t c = 0; c < row.size(); ++c) {
        const double weight = smoothing / row.size() +
                              (static_cast<std::int64_t>(c) == label ? 1.0 - smoothing : 0.0);
        result += weight * (std::log(total) - (row[c] - maximum));
    }
    return result;
}

} // namespace reference::loss_extended
