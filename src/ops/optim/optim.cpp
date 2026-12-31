// Optimizer steps as elementwise ops (axpby, affine, sqrt, div), so they run on every device.
#include <mensurflow/blas/level1.hpp>
#include <mensurflow/elementwise.hpp>
#include <mensurflow/optim.hpp>
#include <mensurflow/reduction.hpp>

#include "ops/elementwise/elementwise.hpp"
#include "ops/ops.hpp"
#include "ops/tuned.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace mensurflow {

static void require_like(const char* op, const char* name, const Tensor& t, const Tensor& parameter) {
    require_dtype(op, name, t, {DType::f32});
    require_shape(op, name, t, parameter.shape);
}

void sgd(Tensor& parameter, const Tensor& gradient, float lr, float momentum, float weight_decay, Tensor* momentum_buffer,
         Kernel how) {
    const TunedScope tuned("sgd", gpu_use, how, {parameter, gradient, momentum_buffer ? *momentum_buffer : Tensor{}}, {{"momentum", momentum != 0, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { Tensor p = in[0], buffer = in[2]; sgd(p, in[1], lr, momentum, weight_decay, momentum_buffer ? &buffer : nullptr, k); });
    how = tuned.how;
    require_dtype("sgd", "parameter", parameter, {DType::f32});
    require_like("sgd", "gradient", gradient, parameter);
    if (momentum < 0 || weight_decay < 0) {
        op_error("sgd", "momentum and weight_decay must not be negative");
    }
    Tensor g = weight_decay != 0 ? binary(BinaryOp::axpby, gradient, parameter, how, 1, weight_decay) : gradient;
    if (momentum != 0) {
        if (!momentum_buffer) {
            op_error("sgd", "momentum needs a momentum_buffer");
        }
        Tensor& buffer = *momentum_buffer;
        buffer = buffer.storage ? binary(BinaryOp::axpby, buffer, g, how, momentum, 1) : copy(g, how);
        g = buffer;
    }
    parameter = binary(BinaryOp::axpby, parameter, g, how, 1, -lr);
}

// The Adam update of parameter from g (weight decay already in g, or applied to the parameter).
static void adam_update(const char* op, Tensor& parameter, const Tensor& g, Tensor& m, Tensor& v, float lr, int64_t step,
                        float beta1, float beta2, float eps, const Kernel& how) {
    require_like(op, "first_moment", m, parameter);
    require_like(op, "second_moment", v, parameter);
    if (step < 1 || !(beta1 >= 0 && beta1 < 1) || !(beta2 >= 0 && beta2 < 1) || !(eps >= 0)) {
        op_error(op, "needs step >= 1, betas in [0, 1) and eps >= 0");
    }
    m = binary(BinaryOp::axpby, m, g, how, beta1, 1 - beta1);
    v = binary(BinaryOp::axpby, v, square(g, how), how, beta2, 1 - beta2);
    const double bias1 = 1 - std::pow(double(beta1), double(step)), bias2 = 1 - std::pow(double(beta2), double(step));
    // p -= lr / bias1 * m / (sqrt(v / bias2) + eps) = lr / bias1 * m / (sqrt(v) / sqrt(bias2) + eps)
    const Tensor denominator = unary(UnaryOp::affine, sqrt(v, how), how, float(1 / std::sqrt(bias2)), eps);
    parameter = binary(BinaryOp::axpby, parameter, div(m, denominator, how), how, 1, float(-lr / bias1));
}

void adam(Tensor& parameter, const Tensor& gradient, Tensor& first_moment, Tensor& second_moment, float lr, int64_t step,
          float beta1, float beta2, float eps, float weight_decay, Kernel how) {
    const TunedScope tuned("adam", gpu_use, how, {parameter, gradient, first_moment, second_moment}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { Tensor p = in[0], m = in[2], v = in[3]; adam(p, in[1], m, v, lr, step, beta1, beta2, eps, weight_decay, k); });
    how = tuned.how;
    require_dtype("adam", "parameter", parameter, {DType::f32});
    require_like("adam", "gradient", gradient, parameter);
    const Tensor g = weight_decay != 0 ? binary(BinaryOp::axpby, gradient, parameter, how, 1, weight_decay) : gradient;
    adam_update("adam", parameter, g, first_moment, second_moment, lr, step, beta1, beta2, eps, how);
}

void adamw(Tensor& parameter, const Tensor& gradient, Tensor& first_moment, Tensor& second_moment, float lr, int64_t step,
           float beta1, float beta2, float eps, float weight_decay, Kernel how) {
    const TunedScope tuned("adamw", gpu_use, how, {parameter, gradient, first_moment, second_moment}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { Tensor p = in[0], m = in[2], v = in[3]; adamw(p, in[1], m, v, lr, step, beta1, beta2, eps, weight_decay, k); });
    how = tuned.how;
    require_dtype("adamw", "parameter", parameter, {DType::f32});
    require_like("adamw", "gradient", gradient, parameter);
    if (weight_decay != 0) {
        parameter = scal(1 - lr * weight_decay, parameter, how);
    }
    adam_update("adamw", parameter, gradient, first_moment, second_moment, lr, step, beta1, beta2, eps, how);
}

float clip_grad_norm(std::vector<Tensor>& gradients, float max_norm, float norm_type, Kernel how) {
    const TunedScope tuned("clip_grad_norm", gpu_use, how, gradients, {{"count", int64_t(gradients.size()), false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { std::vector<Tensor> g = in; clip_grad_norm(g, max_norm, norm_type, k); });
    how = tuned.how;
    if (!(max_norm >= 0) || !(norm_type > 0)) {
        op_error("clip_grad_norm", "needs max_norm >= 0 and a positive norm_type (or INFINITY)");
    }
    double total = 0;
    for (const Tensor& g : gradients) {
        const double n = item(to(norm(g, norm_type, {}, false, how), cpu()));
        total = std::isinf(norm_type) ? std::max(total, n) : total + std::pow(n, double(norm_type));
    }
    total = std::isinf(norm_type) ? total : std::pow(total, 1.0 / norm_type);
    const double coefficient = double(max_norm) / (total + 1e-6);
    if (coefficient < 1) {
        for (Tensor& g : gradients) {
            g = scal(float(coefficient), g, how);
        }
    }
    return float(total);
}

} // namespace mensurflow
