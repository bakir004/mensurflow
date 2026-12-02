// Validation, dispatch and gradient recording for seeded RNG and dropout, randperm, and the
// Xavier / He initializers built on uniform and normal.
#include "mensurflow/ops/random.hpp"

#include "core/autograd.hpp"
#include "core/dispatcher.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace mensurflow {

namespace {

void require_probability(float probability, const char* op) {
    if (!std::isfinite(probability) || probability < 0.0f || probability > 1.0f) {
        throw std::invalid_argument(std::string(op) + ": probability must be finite and in [0, 1]");
    }
}

void require_stream(std::int64_t count, std::uint64_t offset, const char* op) {
    if (count > 0 && static_cast<std::uint64_t>(count - 1) >
                         std::numeric_limits<std::uint64_t>::max() - offset) {
        throw std::invalid_argument(std::string(op) + ": sample offset overflows uint64_t");
    }
}

Tensor random_op(detail::OpId op, Shape shape, float alpha, float beta, std::uint64_t seed,
                 std::uint64_t offset, Execution execution) {
    validate_shape(shape);
    require_stream(numel(shape), offset, detail::op_name(op));
    Tensor out = Tensor::empty(std::move(shape), DType::F32);
    detail::OpArgs args{{}, {out}};
    args.alpha = alpha;
    args.beta = beta;
    args.seed = seed;
    args.offset = offset;
    detail::dispatch(op, args, execution);
    return out;
}

} // namespace

Tensor uniform(Shape shape, float low, float high, std::uint64_t seed, std::uint64_t offset,
               Execution execution) {
    if (!std::isfinite(low) || !std::isfinite(high) || low > high) {
        throw std::invalid_argument("uniform: bounds must be finite and low <= high");
    }
    return random_op(detail::OpId::Uniform, std::move(shape), low, high, seed, offset, execution);
}

Tensor normal(Shape shape, float mean, float stddev, std::uint64_t seed, std::uint64_t offset,
              Execution execution) {
    if (!std::isfinite(mean) || !std::isfinite(stddev) || stddev < 0.0f) {
        throw std::invalid_argument("normal: mean and stddev must be finite, stddev >= 0");
    }
    return random_op(detail::OpId::Normal, std::move(shape), mean, stddev, seed, offset, execution);
}

Tensor bernoulli(Shape shape, float probability, std::uint64_t seed, std::uint64_t offset,
                 Execution execution) {
    require_probability(probability, "bernoulli");
    return random_op(detail::OpId::Bernoulli, std::move(shape), probability, 0.0f, seed, offset,
                     execution);
}

Tensor randperm(std::int64_t n, std::uint64_t seed, Execution execution) {
    if (n < 0) {
        throw std::invalid_argument("randperm: n must be non-negative, got " + std::to_string(n));
    }
    Tensor out = Tensor::empty({n}, DType::I64);
    detail::OpArgs args{{}, {out}};
    args.seed = seed;
    detail::dispatch(detail::OpId::Randperm, args, execution);
    return out;
}

Fans fans(const Shape& shape) {
    validate_shape(shape);
    if (shape.size() < 2) {
        throw std::invalid_argument("fans: the fan of a tensor of rank " +
                                    std::to_string(shape.size()) +
                                    " is not defined (needs rank 2 or more)");
    }
    std::int64_t receptive = 1;
    for (std::size_t d = 2; d < shape.size(); ++d) {
        receptive *= shape[d];
    }
    return {shape[1] * receptive, shape[0] * receptive};
}

namespace {

// The gain in double, so the initializers round their scale only once.
double gain_of(Nonlinearity nonlinearity, float param) {
    switch (nonlinearity) {
    case Nonlinearity::Linear:
    case Nonlinearity::Sigmoid:
        return 1.0;
    case Nonlinearity::Tanh:
        return 5.0 / 3.0;
    case Nonlinearity::Relu:
        return std::sqrt(2.0);
    case Nonlinearity::LeakyRelu:
        if (!std::isfinite(param)) {
            throw std::invalid_argument("calculate_gain: the negative slope must be finite");
        }
        return std::sqrt(2.0 / (1.0 + static_cast<double>(param) * param));
    case Nonlinearity::Selu:
        return 0.75;
    }
    throw std::invalid_argument("calculate_gain: invalid nonlinearity");
}

} // namespace

float calculate_gain(Nonlinearity nonlinearity, float param) {
    return static_cast<float>(gain_of(nonlinearity, param));
}

namespace {

// Uniform in [-bound, bound) or normal with standard deviation `spread`; a shape without elements
// has nothing to draw (its fan may be zero).
Tensor initialize(Shape shape, bool uniform_values, double spread, std::uint64_t seed,
                  std::uint64_t offset, Execution execution, const char* op) {
    if (!std::isfinite(spread) || spread < 0.0) {
        throw std::invalid_argument(std::string(op) + ": the gain must be finite and >= 0");
    }
    if (numel(shape) == 0) {
        return Tensor::empty(std::move(shape), DType::F32);
    }
    const auto s = static_cast<float>(spread);
    return uniform_values ? uniform(std::move(shape), -s, s, seed, offset, execution)
                          : normal(std::move(shape), 0.0f, s, seed, offset, execution);
}

double xavier_spread(const Shape& shape, float gain, double numerator) {
    const Fans f = fans(shape);
    const std::int64_t total = f.in + f.out;
    return total == 0 ? 0.0 : gain * std::sqrt(numerator / static_cast<double>(total));
}

double kaiming_spread(const Shape& shape, float a, FanMode mode, Nonlinearity nonlinearity,
                      double numerator) {
    const Fans f = fans(shape);
    const std::int64_t fan = mode == FanMode::FanIn ? f.in : f.out;
    return fan == 0 ? 0.0
                    : gain_of(nonlinearity, a) * std::sqrt(numerator / static_cast<double>(fan));
}

} // namespace

Tensor xavier_uniform(Shape shape, float gain, std::uint64_t seed, std::uint64_t offset,
                      Execution execution) {
    const double bound = xavier_spread(shape, gain, 6.0);
    return initialize(std::move(shape), true, bound, seed, offset, execution, "xavier_uniform");
}

Tensor xavier_normal(Shape shape, float gain, std::uint64_t seed, std::uint64_t offset,
                     Execution execution) {
    const double stddev = xavier_spread(shape, gain, 2.0);
    return initialize(std::move(shape), false, stddev, seed, offset, execution, "xavier_normal");
}

Tensor kaiming_uniform(Shape shape, float a, FanMode mode, Nonlinearity nonlinearity,
                       std::uint64_t seed, std::uint64_t offset, Execution execution) {
    const double bound = kaiming_spread(shape, a, mode, nonlinearity, 3.0);
    return initialize(std::move(shape), true, bound, seed, offset, execution, "kaiming_uniform");
}

Tensor kaiming_normal(Shape shape, float a, FanMode mode, Nonlinearity nonlinearity,
                      std::uint64_t seed, std::uint64_t offset, Execution execution) {
    const double stddev = kaiming_spread(shape, a, mode, nonlinearity, 1.0);
    return initialize(std::move(shape), false, stddev, seed, offset, execution, "kaiming_normal");
}

DropoutResult dropout(const Tensor& x, float probability, bool training, std::uint64_t seed,
                      std::uint64_t offset, Execution execution) {
    if (!x.defined()) {
        throw std::invalid_argument("dropout: undefined tensor");
    }
    require_probability(probability, "dropout");
    require_stream(x.numel(), offset, "dropout");
    Tensor out = Tensor::empty(x.shape(), x.dtype(), x.device());
    const Tensor mask = Tensor::empty(x.shape(), DType::Bool, x.device());
    detail::OpArgs args{{x.contiguous()}, {out, mask}};
    args.alpha = probability;
    args.training = training;
    args.seed = seed;
    args.offset = offset;
    detail::dispatch(detail::OpId::Dropout, args, execution);
    if (x.requires_grad() && detail::autograd::enabled()) {
        Tensor saved_mask = Tensor::empty(mask.shape(), mask.dtype(), mask.device());
        saved_mask.copy_from(mask);
        detail::AutogradAccess::record(
            out, {x}, [x, saved_mask, probability, training, execution](const Tensor& gradient) {
                detail::autograd::NoGradGuard guard;
                detail::autograd::propagate(
                    x, dropout_backward(gradient, saved_mask, probability, training, execution));
            });
    }
    return {out, mask};
}

Tensor dropout_backward(const Tensor& gradient, const Tensor& mask, float probability,
                        bool training, Execution execution) {
    if (!gradient.defined() || !mask.defined()) {
        throw std::invalid_argument("dropout_backward: undefined tensor");
    }
    require_probability(probability, "dropout_backward");
    if (mask.dtype() != DType::Bool || gradient.shape() != mask.shape() ||
        gradient.device() != mask.device()) {
        throw std::invalid_argument(
            "dropout_backward: mask must be Bool with gradient shape/device");
    }
    Tensor out = Tensor::empty(gradient.shape(), gradient.dtype(), gradient.device());
    detail::OpArgs args{{gradient.contiguous(), mask.contiguous()}, {out}};
    args.alpha = probability;
    args.training = training;
    detail::dispatch(detail::OpId::DropoutBackward, args, execution);
    return out;
}

} // namespace mensurflow
