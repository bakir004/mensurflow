// Seeded CPU random generation and dropout, randperm, and the Xavier / He initializers. All random
// values come from Philox4x32-10.
#pragma once

#include "mensurflow/execution.hpp"
#include "mensurflow/tensor.hpp"

#include <cstdint>

namespace mensurflow {

// Factories return new contiguous F32 tensors on the CPU. Shape {} produces one scalar;
// zero dimensions produce an empty tensor. There is no global RNG state: an identical seed,
// offset and distribution produces identical values on every CPU thread count. offset counts
// output elements (not Philox blocks), so adjoining calls can continue a stream with offset+n.
// Values are reproducible within a build; normal's transcendental rounding may differ across
// platforms. Unsupported execution devices throw, including for empty tensors.
// offset + numel(shape) - 1 must fit in uint64_t for a nonempty result.

// Uniform values in [low, high). Finite low <= high is required; low == high gives a constant.
Tensor uniform(Shape shape, float low = 0.0f, float high = 1.0f, std::uint64_t seed = 0,
               std::uint64_t offset = 0, Execution execution = Execution::Auto);

// Gaussian values, using Box-Muller. mean and stddev must be finite, stddev >= 0.
// stddev == 0 gives mean. Very large finite parameters can overflow F32 outputs.
Tensor normal(Shape shape, float mean = 0.0f, float stddev = 1.0f, std::uint64_t seed = 0,
              std::uint64_t offset = 0, Execution execution = Execution::Auto);

// F32 values 0 or 1, with probability of 1 equal to probability (finite, in [0, 1]).
Tensor bernoulli(Shape shape, float probability = 0.5f, std::uint64_t seed = 0,
                 std::uint64_t offset = 0, Execution execution = Execution::Auto);

struct DropoutResult {
    Tensor output;
    Tensor mask;
};

// A uniformly random permutation of 0 .. n-1 as an I64 tensor [n] (n >= 0), for shuffling data,
// like torch.randperm but with the seeded Philox stream of the factories above: the same seed gives
// the same permutation at every thread count. Every index gets a 64-bit random key and the
// permutation sorts the indices by key, with the index itself as the tie-break.
Tensor randperm(std::int64_t n, std::uint64_t seed = 0, Execution execution = Execution::Auto);

// Initialization of weights from their fan, as torch.nn.init. For a weight of rank >= 2,
// fan_in = shape[1] * receptive and fan_out = shape[0] * receptive, where receptive is the product
// of the remaining dimensions (a convolution kernel's size): [out, in] for a linear layer,
// [out, in, kh, kw] for conv2d. Rank 0 and 1 are rejected, as in torch.
struct Fans {
    std::int64_t in = 0;
    std::int64_t out = 0;
};

Fans fans(const Shape& shape);

// The gain torch.nn.init.calculate_gain recommends for a nonlinearity: 1 for Linear and Sigmoid,
// 5/3 for Tanh, sqrt(2) for Relu, sqrt(2 / (1 + slope^2)) for LeakyRelu with negative slope
// `param`, and 3/4 for Selu.
enum class Nonlinearity { Linear, Sigmoid, Tanh, Relu, LeakyRelu, Selu };
float calculate_gain(Nonlinearity nonlinearity, float param = 0.01f);

// Xavier (Glorot) initialization: uniform in [-a, a] with a = gain * sqrt(6 / (fan_in + fan_out)),
// or normal with standard deviation gain * sqrt(2 / (fan_in + fan_out)). Built on uniform / normal,
// with their seed and offset (uniform draws from [-a, a)).
Tensor xavier_uniform(Shape shape, float gain = 1.0f, std::uint64_t seed = 0,
                      std::uint64_t offset = 0, Execution execution = Execution::Auto);
Tensor xavier_normal(Shape shape, float gain = 1.0f, std::uint64_t seed = 0,
                     std::uint64_t offset = 0, Execution execution = Execution::Auto);

// He (Kaiming) initialization: with fan = fan_in (FanMode::FanIn, keeps the forward variance) or
// fan_out (FanMode::FanOut, keeps the backward variance) and
// gain = calculate_gain(nonlinearity, a), uniform in [-b, b] with b = gain * sqrt(3 / fan), or
// normal with standard deviation gain / sqrt(fan). The defaults are torch's: a = 0, fan_in,
// LeakyRelu (so gain = sqrt(2)).
enum class FanMode { FanIn, FanOut };
Tensor kaiming_uniform(Shape shape, float a = 0.0f, FanMode mode = FanMode::FanIn,
                       Nonlinearity nonlinearity = Nonlinearity::LeakyRelu, std::uint64_t seed = 0,
                       std::uint64_t offset = 0, Execution execution = Execution::Auto);
Tensor kaiming_normal(Shape shape, float a = 0.0f, FanMode mode = FanMode::FanIn,
                      Nonlinearity nonlinearity = Nonlinearity::LeakyRelu, std::uint64_t seed = 0,
                      std::uint64_t offset = 0, Execution execution = Execution::Auto);

// Inverted dropout: training keeps each element with probability 1-probability and scales
// kept values by 1/(1-probability). Dropped values are +0, even for NaN/Inf inputs. At p=1
// the output is all zero. Evaluation and p=0 copy x and return an all-true mask.
// Returns a fresh F32 output and Bool mask of x.shape() on x.device(); views are accepted.
// Autograd saves a private copy of the mask, so changes to the returned mask do not affect it.
// CPU F32 only. Undefined tensors or invalid probability throw invalid_argument;
// unsupported dtype/backend throws NotImplemented, including empty inputs.
DropoutResult dropout(const Tensor& x, float probability = 0.5f, bool training = true,
                      std::uint64_t seed = 0, std::uint64_t offset = 0,
                      Execution execution = Execution::Auto);

// Applies the forward mask and scaling to an upstream F32 gradient. mask must be Bool,
// with the same shape and device. Use the same probability and training as in forward.
Tensor dropout_backward(const Tensor& gradient, const Tensor& mask, float probability = 0.5f,
                        bool training = true, Execution execution = Execution::Auto);

} // namespace mensurflow
