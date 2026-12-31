// Shared helpers for the example programs: the same inputs as client.py, bit for bit, and results
// printed as one JSON object so compare.py can check them against the Python version.
#pragma once

#include <mensurflow.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <vector>

namespace mf = mensurflow;

// The library's types without the prefix; functions keep mf:: so a call shows where it comes from.
using mf::Tensor;
using mf::Device;
using mf::Shape;
using mf::Kernel;
using mf::DotKernel;
using mf::GemmKernel;
using mf::GemmTiles;
using mf::GemmParams;

namespace client {

// xorshift32. The state must not be 0. client.py has the same generator.
struct Rng {
    uint32_t state;
};

inline uint32_t next(Rng& rng) {
    uint32_t x = rng.state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng.state = x;
    return x;
}

// The top 24 bits as k / 2^23 - 1, in [-1, 1). Every step is exact in float32, so C++ and Python
// get identical values. scale must be a power of two, so the product stays exact too.
inline float uniform(Rng& rng, float scale) {
    return (float(next(rng) >> 8) * (1.0f / 8388608.0f) - 1.0f) * scale;
}

// Where the example runs: the device from --device (the default device), else the best one. Like
// client.device() in client.py.
inline Device device() {
    const Device chosen = mf::default_device();
    return chosen.kind == mf::DeviceKind::automatic ? mf::best_device() : chosen;
}

// A tensor of uniform values, made on the host and moved to device() (ops never move their inputs, so the
// examples put their data where they run, like client.random_tensor(rng, shape, dev) does). Tensors must
// be drawn in the same order as in the Python version.
inline Tensor random_tensor(Rng& rng, Shape shape, float scale = 1.0f) {
    int64_t count = 1;
    for (int64_t size : shape) {
        count *= size;
    }
    std::vector<float> data(static_cast<size_t>(count));
    for (float& value : data) {
        value = uniform(rng, scale);
    }
    return mf::to(mf::tensor(data, shape), device());
}

// Every value of a tensor, in row-major order.
inline std::vector<double> values(const Tensor& t) {
    std::vector<float> host = mf::to_vector(t);
    return std::vector<double>(host.begin(), host.end());
}

// The first `count` values, in row-major order.
inline std::vector<double> head(const Tensor& t, int count) {
    std::vector<double> all = values(t);
    all.resize(std::min(all.size(), size_t(count)));
    return all;
}

// The sum of every value, added in row-major order in double precision (the same order as client.py).
inline double total(const Tensor& t) {
    double sum = 0;
    for (double value : values(t)) {
        sum += value;
    }
    return sum;
}

struct Field {
    const char* name;
    std::vector<double> values; // one value is printed as a number, more as a list
};

inline void print_number(double value) {
    if (std::isnan(value)) {
        std::printf("NaN");
    } else if (std::isinf(value)) {
        std::printf(value > 0 ? "Infinity" : "-Infinity");
    } else {
        std::printf("%.9g", value);
    }
}

// Prints {"program": ..., "device": ..., "results": {...}} on one line, like client.report().
inline void report(const char* program, std::initializer_list<Field> fields) {
    std::printf("{\"program\": \"%s\", \"device\": \"%s\", \"results\": {", program,
                mf::name(device()).c_str());
    bool first_field = true;
    for (const Field& field : fields) {
        std::printf("%s\"%s\": ", first_field ? "" : ", ", field.name);
        first_field = false;
        if (field.values.size() == 1) {
            print_number(field.values[0]);
            continue;
        }
        std::printf("[");
        for (size_t i = 0; i < field.values.size(); ++i) {
            if (i > 0) {
                std::printf(", ");
            }
            print_number(field.values[i]);
        }
        std::printf("]");
    }
    std::printf("}}\n");
}

} // namespace client
