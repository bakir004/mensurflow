// Random tensors: counter-based, element i = splitmix64(seed, i), filled in parallel on the host.
#include <mensurflow/elementwise.hpp>
#include <mensurflow/random.hpp>

#include "ops/ops.hpp"
#include "ops/tuned.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <string>

namespace mensurflow {

static std::atomic<uint64_t> global_seed{0x5eed5eedULL};

void manual_seed(uint64_t seed) { global_seed = seed; }

// A different seed for each call that passes 0.
static uint64_t seed_of(uint64_t seed) { return seed != 0 ? seed : global_seed.fetch_add(0x9e3779b97f4a7c15ULL) + 1; }

static uint64_t mix(uint64_t seed, uint64_t i) {
    uint64_t z = seed * 0xd1b54a32d192ed03ULL + i * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double unit(uint64_t seed, uint64_t i) { return double(mix(seed, i) >> 11) * 0x1.0p-53; } // [0, 1)

static void require_shape_ok(const char* op, const Shape& shape) {
    for (int64_t s : shape) {
        if (s < 0) {
            op_error(op, "negative size in " + shape_text(shape));
        }
    }
}

Tensor uniform(Shape shape, float low, float high, uint64_t seed) {
    require_shape_ok("uniform", shape);
    if (!(low <= high)) {
        op_error("uniform", "needs low <= high");
    }
    const uint64_t s = seed_of(seed);
    Tensor out = empty(std::move(shape), DType::f32);
    float* o = data<float>(out);
    const int64_t n = numel(out);
#pragma omp parallel for schedule(static) if (n > 65536)
    for (int64_t i = 0; i < n; ++i) {
        o[i] = std::min(float(low + (double(high) - low) * unit(s, uint64_t(i))), std::nextafter(high, low));
    }
    if (low == high) {
        std::fill(o, o + n, low);
    }
    return out;
}

Tensor normal(Shape shape, float mean, float stddev, uint64_t seed) {
    require_shape_ok("normal", shape);
    if (!(stddev >= 0)) {
        op_error("normal", "stddev must not be negative");
    }
    const uint64_t s = seed_of(seed);
    Tensor out = empty(std::move(shape), DType::f32);
    float* o = data<float>(out);
    const int64_t n = numel(out);
#pragma omp parallel for schedule(static) if (n > 65536)
    for (int64_t i = 0; i < n; ++i) { // Box-Muller from two uniforms of element i
        const double u1 = 1.0 - unit(s, 2 * uint64_t(i)), u2 = unit(s, 2 * uint64_t(i) + 1);
        o[i] = float(mean + stddev * std::sqrt(-2.0 * std::log(u1)) * std::cos(2 * M_PI * u2));
    }
    return out;
}

Tensor bernoulli(Shape shape, float probability, uint64_t seed) {
    require_shape_ok("bernoulli", shape);
    if (!(probability >= 0 && probability <= 1)) {
        op_error("bernoulli", "probability must be in [0, 1]");
    }
    const uint64_t s = seed_of(seed);
    Tensor out = empty(std::move(shape), DType::boolean);
    uint8_t* o = data<uint8_t>(out);
    const int64_t n = numel(out);
#pragma omp parallel for schedule(static) if (n > 65536)
    for (int64_t i = 0; i < n; ++i) {
        o[i] = unit(s, uint64_t(i)) < probability;
    }
    return out;
}

Tensor randperm(int64_t n, uint64_t seed) {
    if (n < 0) {
        op_error("randperm", "n must not be negative");
    }
    const uint64_t s = seed_of(seed);
    std::vector<int64_t> v(static_cast<size_t>(n));
    std::iota(v.begin(), v.end(), 0);
    for (int64_t i = n - 1; i > 0; --i) { // Fisher-Yates
        std::swap(v[size_t(i)], v[size_t(mix(s, uint64_t(i)) % uint64_t(i + 1))]);
    }
    return int_tensor(v, {n});
}

DropoutResult dropout(const Tensor& x, float probability, bool training, uint64_t seed, Kernel how) {
    const TunedScope tuned("dropout", cpu_simd_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { dropout(in[0], probability, training, seed, k); });
    how = tuned.how;
    require_dtype("dropout", "x", x, {DType::f32});
    if (!(probability >= 0 && probability <= 1)) {
        op_error("dropout", "probability must be in [0, 1]");
    }
    if (!training || probability == 0) {
        return {x, Tensor{}};
    }
    Kernel k = how;
    k.device = op_device("dropout", how.device, {{"x", &x}});
    if (k.device.kind != DeviceKind::cpu) {
        not_implemented("dropout", k.device);
    }
    DropoutResult r;
    r.mask = bernoulli(x.shape, 1 - probability, seed);
    const float keep = probability == 1 ? 0.0f : 1.0f / (1 - probability);
    r.output = where(r.mask, mul(x, full({}, keep), k), zeros({}), k);
    return r;
}

float calculate_gain(Nonlinearity nonlinearity, float param) {
    switch (nonlinearity) {
    case Nonlinearity::tanh:
        return 5.0f / 3;
    case Nonlinearity::relu:
        return std::sqrt(2.0f);
    case Nonlinearity::leaky_relu:
        return std::sqrt(2.0f / (1 + param * param));
    case Nonlinearity::selu:
        return 0.75f;
    case Nonlinearity::linear:
    case Nonlinearity::sigmoid:
        break;
    }
    return 1;
}

// fan_in = in * receptive field, fan_out = out * receptive field, of a weight [out, in, ...kernel].
static void fans(const char* op, const Shape& shape, double& fan_in, double& fan_out) {
    if (shape.size() < 2) {
        op_error(op, "needs a weight of at least 2 axes [out, in, ...], got " + shape_text(shape));
    }
    double field = 1;
    for (size_t d = 2; d < shape.size(); ++d) {
        field *= double(shape[d]);
    }
    fan_in = double(shape[1]) * field;
    fan_out = double(shape[0]) * field;
}

Tensor xavier_uniform(Shape shape, float gain, uint64_t seed) {
    double in = 0, out = 0;
    fans("xavier_uniform", shape, in, out);
    const float bound = float(gain * std::sqrt(6.0 / (in + out)));
    return uniform(std::move(shape), -bound, bound, seed);
}

Tensor xavier_normal(Shape shape, float gain, uint64_t seed) {
    double in = 0, out = 0;
    fans("xavier_normal", shape, in, out);
    return normal(std::move(shape), 0, float(gain * std::sqrt(2.0 / (in + out))), seed);
}

Tensor kaiming_uniform(Shape shape, float a, FanMode mode, Nonlinearity nonlinearity, uint64_t seed) {
    double in = 0, out = 0;
    fans("kaiming_uniform", shape, in, out);
    const float bound = float(calculate_gain(nonlinearity, a) * std::sqrt(3.0 / (mode == FanMode::fan_in ? in : out)));
    return uniform(std::move(shape), -bound, bound, seed);
}

Tensor kaiming_normal(Shape shape, float a, FanMode mode, Nonlinearity nonlinearity, uint64_t seed) {
    double in = 0, out = 0;
    fans("kaiming_normal", shape, in, out);
    return normal(std::move(shape), 0, float(calculate_gain(nonlinearity, a) / std::sqrt(mode == FanMode::fan_in ? in : out)),
                  seed);
}

} // namespace mensurflow
