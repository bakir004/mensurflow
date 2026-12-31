// Random tensors and initializers, made on `device`: the host by default, or a GPU, which generates them
// there without an upload. The controllers are src/ops/random/.
//
// Element i of a call is a hash of (seed, i), so a seed always gives the same values, on any machine,
// device and thread count (normal's within float rounding of log and cos). seed 0 takes the next seed from a global generator, so successive calls differ; set it
// with manual_seed() for a reproducible program.
#pragma once

#include <mensurflow/device.hpp>
#include <mensurflow/kernel.hpp>
#include <mensurflow/tensor.hpp>

#include <cstdint>

namespace mensurflow {

void manual_seed(uint64_t seed);

Tensor uniform(Shape shape, float low = 0, float high = 1, uint64_t seed = 0, Device device = cpu()); // in [low, high)
Tensor normal(Shape shape, float mean = 0, float stddev = 1, uint64_t seed = 0, Device device = cpu());
Tensor bernoulli(Shape shape, float probability = 0.5f, uint64_t seed = 0, Device device = cpu()); // bool
Tensor randperm(int64_t n, uint64_t seed = 0, Device device = cpu()); // i64, a permutation of 0..n-1

// Zeroes each element with the given probability and scales the rest by 1 / (1 - probability); returns x
// unchanged (and no mask) when not training. Runs where x is.
struct DropoutResult {
    Tensor output, mask; // mask: bool, true where kept
};
DropoutResult dropout(const Tensor& x, float probability = 0.5f, bool training = true, uint64_t seed = 0,
                      Kernel how = {});

// The initializers of torch.nn.init, from the fans of a weight of shape [out, in, ...kernel].
enum class Nonlinearity { linear, sigmoid, tanh, relu, leaky_relu, selu };
float calculate_gain(Nonlinearity nonlinearity, float param = 0.01f);
enum class FanMode { fan_in, fan_out };
Tensor xavier_uniform(Shape shape, float gain = 1, uint64_t seed = 0, Device device = cpu());
Tensor xavier_normal(Shape shape, float gain = 1, uint64_t seed = 0, Device device = cpu());
Tensor kaiming_uniform(Shape shape, float a = 0, FanMode mode = FanMode::fan_in,
                       Nonlinearity nonlinearity = Nonlinearity::leaky_relu, uint64_t seed = 0, Device device = cpu());
Tensor kaiming_normal(Shape shape, float a = 0, FanMode mode = FanMode::fan_in,
                      Nonlinearity nonlinearity = Nonlinearity::leaky_relu, uint64_t seed = 0, Device device = cpu());

} // namespace mensurflow
