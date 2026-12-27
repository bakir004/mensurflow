// Inputs and expected bits for relu, shared by gpu_relu_test (public API, every device) and
// cuda_kernel_source_test (the CUDA kernel's source run on the CPU).
#pragma once

#include "mensurflow/tensor.hpp"

#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace reference {

inline float from_bits(std::uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

inline std::vector<std::uint32_t> to_bits(const std::vector<float>& values) {
    std::vector<std::uint32_t> bits(values.size());
    if (!values.empty()) {
        std::memcpy(bits.data(), values.data(), values.size() * sizeof(float));
    }
    return bits;
}

// relu on the bit pattern, so it shares no float comparison with any kernel: a set sign bit gives
// +0, except for -0 and for NaNs, which keep their bits.
inline std::uint32_t relu_bits(std::uint32_t x) {
    const std::uint32_t magnitude = x & 0x7fffffffu;
    const bool negative = (x >> 31) != 0 && magnitude != 0 && magnitude <= 0x7f800000u;
    return negative ? 0u : x;
}

inline std::vector<std::uint32_t> relu_bits(const std::vector<float>& x) {
    std::vector<std::uint32_t> bits = to_bits(x);
    for (auto& b : bits) {
        b = relu_bits(b);
    }
    return bits;
}

// Zeros, the smallest and largest denormals, the smallest and largest normals, 1, infinities and
// quiet NaNs with payloads, in both signs.
inline std::vector<float> relu_special_values() {
    std::vector<float> values;
    for (const std::uint32_t magnitude :
         {0x00000000u, 0x00000001u, 0x007fffffu, 0x00800000u, 0x3f800000u, 0x7f7fffffu, 0x7f800000u,
          0x7fc00000u, 0x7fc12345u, 0x7fffffffu}) {
        values.push_back(from_bits(magnitude));
        values.push_back(from_bits(magnitude | 0x80000000u));
    }
    return values;
}

// n different values of both signs, with a special value at every 7th place.
inline std::vector<float> relu_input(std::int64_t n) {
    const std::vector<float> special = relu_special_values();
    std::vector<float> values(static_cast<std::size_t>(n));
    std::uint32_t state = 12345;
    for (std::size_t i = 0; i < values.size(); ++i) {
        state = state * 1664525u + 1013904223u;
        values[i] = i % 7 == 3 ? special[(i / 7) % special.size()]
                               : (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * 8.0f;
    }
    return values;
}

struct ReluView {
    std::string name;
    std::int64_t elements; // of the buffer the view is made from
    std::function<mensurflow::Tensor(const mensurflow::Tensor&)> make; // from that 1-D buffer
};

// Every kind of view the tensor API makes, at sizes around the CUDA kernel's 256-thread blocks.
inline std::vector<ReluView> relu_views() {
    using mensurflow::Shape;
    using mensurflow::Tensor;
    std::vector<ReluView> views;
    for (const std::int64_t n : {1, 2, 255, 256, 257, 511, 512, 513, 4099, 70001}) {
        views.push_back({"contiguous " + std::to_string(n), n, [](const Tensor& t) { return t; }});
    }
    const auto add = [&](const char* name, std::int64_t n,
                         std::function<Tensor(const Tensor&)> make) {
        views.push_back({name, n, std::move(make)});
    };
    add("0-d", 1, [](const Tensor& t) { return t.view({}); });
    add("offset", 1000, [](const Tensor& t) { return t.slice(0, 37, 1000, 1); });
    add("step 3 with offset", 3001, [](const Tensor& t) { return t.slice(0, 1, 3001, 3); });
    add("one element of a stepped view", 9, [](const Tensor& t) { return t.slice(0, 5, 6, 2); });
    add("transposed", 67 * 131, [](const Tensor& t) { return t.view({67, 131}).transpose(0, 1); });
    add("sliced rows and columns", 50 * 90,
        [](const Tensor& t) { return t.view({50, 90}).slice(0, 1, 50, 2).slice(1, 2, 90, 3); });
    add("contiguous rows with gaps", 40 * 64,
        [](const Tensor& t) { return t.view({40, 64}).slice(1, 0, 33, 1); });
    add("broadcast scalar", 1, [](const Tensor& t) { return t.expand({777}); });
    add("broadcast rows", 53, [](const Tensor& t) { return t.view({1, 53}).expand({29, 53}); });
    add("broadcast columns", 53, [](const Tensor& t) { return t.view({53, 1}).expand({53, 29}); });
    add("overlapping windows", 200,
        [](const Tensor& t) { return t.as_strided({120, 80}, {1, 1}); });
    add("permuted 3-D", 11 * 13 * 17,
        [](const Tensor& t) { return t.view({11, 13, 17}).transpose(0, 2); });
    add("4-D, sliced, transposed and broadcast", 6 * 5 * 7, [](const Tensor& t) {
        return t.view({6, 1, 5, 7}).expand({6, 4, 5, 7}).slice(3, 1, 7, 2).transpose(0, 2);
    });
    add("9-D, axes reversed", 512, [](const Tensor& t) {
        Tensor v = t.view(Shape(9, 2));
        for (int d = 0; d < 4; ++d) {
            v = v.transpose(d, 8 - d);
        }
        return v;
    });
    return views;
}

} // namespace reference
