// Shared by the public GPU test and the CPU simulation of the CUDA kernels.
#pragma once
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace reference {
struct ExtremaCase {
    std::string name;
    std::vector<float> input;
    float maximum, minimum;
};

inline std::vector<ExtremaCase> extrema_cases() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float tiny = std::numeric_limits<float>::denorm_min();
    std::vector<ExtremaCase> cases{
        {"single negative zero", {-0.0f}, -0.0f, -0.0f},
        {"negative zero tie", {-0.0f, -0.0f}, 0.0f, -0.0f},
        {"mixed zeros", {0.0f, -0.0f}, 0.0f, -0.0f},
        {"reverse zeros", {-0.0f, 0.0f}, 0.0f, -0.0f},
        {"subnormals", {0.0f, tiny, -tiny}, tiny, -tiny},
        {"infinities", {-inf, 0, inf}, inf, -inf},
        {"all negative infinity", std::vector<float>(257, -inf), -inf, -inf},
        {"all positive infinity", std::vector<float>(257, inf), inf, inf},
        {"first NaN", {nan, inf, -inf}, nan, nan},
        {"negative tail", std::vector<float>(255, -7), -7, -7},
        {"positive block", std::vector<float>(256, 7), 7, 7},
    };
    std::vector<float> values(1000003, 3);
    values[262144] = -17;
    values.back() = 91;
    cases.push_back({"grid stride", values, 91, -17});
    values.back() = nan;
    cases.push_back({"last NaN", values, nan, nan});
    std::vector<float> zeros(513, -1);
    zeros.front() = zeros.back() = -0.0f;
    cases.push_back({"zero tie across blocks", zeros, 0.0f, -1});
    return cases;
}

inline bool same_extremum(float actual, float expected) {
    if (std::isnan(expected))
        return std::isnan(actual);
    return actual == expected && std::signbit(actual) == std::signbit(expected);
}
} // namespace reference
