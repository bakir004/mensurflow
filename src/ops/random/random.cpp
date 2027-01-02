// Random tensors: counter-based, element i = splitmix64(seed, i), filled in parallel on the host or by the
// GPU's generate kernel (src/backends/kernels/generate.h) on the device asked for.
#include <mensurflow/elementwise.hpp>
#include <mensurflow/random.hpp>
#include <mensurflow/sort.hpp>

#include "backends/gpu.hpp"
#include "ops/elementwise/elementwise.hpp"

#include "ops/ops.hpp"
#include "ops/tuned.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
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

// [0, 1) from the hash's top 24 bits, each an exact f32: the same on every device (kernels/generate.h).
static float unit(uint64_t seed, uint64_t i) { return float(uint32_t(mix(seed, i) >> 40)) * 0x1.0p-24f; }

static void require_shape_ok(const char* op, const Shape& shape) {
    for (int64_t s : shape) {
        if (s < 0) {
            op_error(op, "negative size in " + shape_text(shape));
        }
    }
}

// The output of a random op on `device` (cpu by default), filled by the GPU's generate kernel there (kind
// as gpu_random) or by `fill` on the host. Both compute element i from (seed, i) in the same f32 steps.
template <class Fill>
static Tensor generated(const char* op, Shape shape, DType dtype, Device device, int kind, uint64_t seed, float a, float b,
                        Fill fill) {
    require_shape_ok(op, shape);
    Kernel how;
    how.device = op_device(op, device, {});
    Tensor out = output_on(std::move(shape), dtype, how.device);
    if (how.device.kind != DeviceKind::cpu) {
        gpu_random(kind, out, seed, a, b, how);
        return out;
    }
    const int64_t n = numel(out);
#pragma omp parallel for schedule(static) if (n > 65536)
    for (int64_t i = 0; i < n; ++i) {
        fill(out, i);
    }
    return out;
}

Tensor uniform(Shape shape, float low, float high, uint64_t seed, Device device) {
    if (!(low <= high)) {
        op_error("uniform", "needs low <= high");
    }
    const uint64_t s = seed_of(seed);
    const float below_high = std::nextafter(high, -INFINITY);
    return generated("uniform", std::move(shape), DType::f32, device, 1, s, low, high, [=](Tensor& out, int64_t i) {
        const float r = low + (high - low) * unit(s, uint64_t(i));
        data<float>(out)[i] = low == high ? low : (r >= high ? below_high : r);
    });
}

Tensor normal(Shape shape, float mean, float stddev, uint64_t seed, Device device) {
    if (!(stddev >= 0)) {
        op_error("normal", "stddev must not be negative");
    }
    const uint64_t s = seed_of(seed);
    return generated("normal", std::move(shape), DType::f32, device, 2, s, mean, stddev, [=](Tensor& out, int64_t i) {
        const float u1 = 1.0f - unit(s, 2 * uint64_t(i)), u2 = unit(s, 2 * uint64_t(i) + 1); // Box-Muller
        data<float>(out)[i] = mean + stddev * std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
    });
}

Tensor bernoulli(Shape shape, float probability, uint64_t seed, Device device) {
    if (!(probability >= 0 && probability <= 1)) {
        op_error("bernoulli", "probability must be in [0, 1]");
    }
    const uint64_t s = seed_of(seed);
    return generated("bernoulli", std::move(shape), DType::boolean, device, 3, s, probability, 0,
                     [=](Tensor& out, int64_t i) { data<uint8_t>(out)[i] = unit(s, uint64_t(i)) < probability; });
}

// The order of the elements' 64-bit hashes (ties, which practically never happen, by index): a sort on
// every device, so a seed gives the same permutation everywhere.
Tensor randperm(int64_t n, uint64_t seed, Device device) {
    if (n < 0) {
        op_error("randperm", "n must not be negative");
    }
    const uint64_t s = seed_of(seed);
    // Keys of 2·log2(n) + 16 random bits instead of 64: two of n keys then tie with a chance of about
    // 2^-16 in all, and the GPU's radix sort skips the passes of the bits no key has.
    int bits = 16;
    while (bits < 64 && (uint64_t(1) << ((bits - 16) / 2)) < uint64_t(n)) {
        bits += 2;
    }
    const Tensor keys = generated("randperm", {n}, DType::i64, device, 4, s, float(64 - bits), 0, [=](Tensor& out, int64_t i) {
        data<int64_t>(out)[i] = int64_t(mix(s, uint64_t(i)) >> (64 - bits));
    });
    return argsort(keys, 0, false, {.device = device_of(keys)});
}

DropoutResult dropout(const Tensor& x, float probability, bool training, uint64_t seed, Kernel how) {
    const TunedScope tuned("dropout", gpu_use, how, {x}, {},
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
    DropoutResult r;
    r.mask = bernoulli(x.shape, 1 - probability, seed, k.device);
    const float keep = probability == 1 ? 0.0f : 1.0f / (1 - probability);
    Tensor scaled = output_on(x.shape, DType::f32, k.device);
    unary_into(UnaryOp::affine, scaled, x, k, keep, 0);
    r.output = where(r.mask, scaled, scalar_on(0, DType::f32, k.device), k);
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

Tensor xavier_uniform(Shape shape, float gain, uint64_t seed, Device device) {
    double in = 0, out = 0;
    fans("xavier_uniform", shape, in, out);
    const float bound = float(gain * std::sqrt(6.0 / (in + out)));
    return uniform(std::move(shape), -bound, bound, seed, device);
}

Tensor xavier_normal(Shape shape, float gain, uint64_t seed, Device device) {
    double in = 0, out = 0;
    fans("xavier_normal", shape, in, out);
    return normal(std::move(shape), 0, float(gain * std::sqrt(2.0 / (in + out))), seed, device);
}

Tensor kaiming_uniform(Shape shape, float a, FanMode mode, Nonlinearity nonlinearity, uint64_t seed, Device device) {
    double in = 0, out = 0;
    fans("kaiming_uniform", shape, in, out);
    const float bound = float(calculate_gain(nonlinearity, a) * std::sqrt(3.0 / (mode == FanMode::fan_in ? in : out)));
    return uniform(std::move(shape), -bound, bound, seed, device);
}

Tensor kaiming_normal(Shape shape, float a, FanMode mode, Nonlinearity nonlinearity, uint64_t seed, Device device) {
    double in = 0, out = 0;
    fans("kaiming_normal", shape, in, out);
    return normal(std::move(shape), 0, float(calculate_gain(nonlinearity, a) / std::sqrt(mode == FanMode::fan_in ? in : out)),
                  seed, device);
}

} // namespace mensurflow
