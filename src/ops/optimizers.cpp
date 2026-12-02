// Validation and dispatch for the in-place optimizer updates and global-norm gradient clipping
// (see ops/optimizers.hpp).
#include "mensurflow/ops/optimizers.hpp"

#include "core/autograd.hpp"
#include "core/dispatcher.hpp"
#include "core/tensor_access.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>

namespace mensurflow {

namespace {

[[noreturn]] void fail(const char* op, const std::string& message) {
    throw std::invalid_argument(std::string(op) + ": " + message);
}

void require_f32_cpu(const Tensor& t, const char* op, const char* what) {
    if (!t.defined()) {
        fail(op, std::string("undefined ") + what);
    }
    if (t.dtype() != DType::F32) {
        fail(op, std::string(what) + " must be F32, got " + dtype_name(t.dtype()));
    }
    if (t.device().type != DeviceType::CPU) {
        fail(op, std::string(what) + " must be on the CPU (optimizers are CPU only so far)");
    }
}

// The tensors that are updated: contiguous, parameter-shaped, and not sharing storage.
void check_updated(const Tensor& parameter, const Tensor& state, const char* op, const char* what) {
    require_f32_cpu(state, op, what);
    if (state.shape() != parameter.shape()) {
        fail(op, std::string(what) + " shape " + to_string(state.shape()) +
                     " does not match the parameter's " + to_string(parameter.shape()));
    }
    if (!state.is_contiguous()) {
        fail(op, std::string(what) + " must be contiguous");
    }
    if (state.shares_storage(parameter)) {
        fail(op, std::string(what) + " must not share storage with the parameter");
    }
}

Tensor check_parameter_and_gradient(const Tensor& parameter, const Tensor& gradient,
                                    const char* op) {
    require_f32_cpu(parameter, op, "parameter");
    require_f32_cpu(gradient, op, "gradient");
    if (gradient.shape() != parameter.shape()) {
        fail(op, "gradient shape " + to_string(gradient.shape()) +
                     " does not match the parameter's " + to_string(parameter.shape()));
    }
    if (!parameter.is_contiguous()) {
        fail(op, "parameter must be contiguous");
    }
    return gradient.contiguous();
}

bool finite_at_least_zero(float value) { return std::isfinite(value) && value >= 0.0f; }

void check_adam_hyperparameters(const char* op, float lr, std::int64_t step, float beta1,
                                float beta2, float eps, float weight_decay) {
    if (step < 1) {
        fail(op, "step counts from 1, got " + std::to_string(step));
    }
    if (!finite_at_least_zero(lr)) {
        fail(op, "learning rate must be finite and >= 0");
    }
    if (!(beta1 >= 0.0f && beta1 < 1.0f) || !(beta2 >= 0.0f && beta2 < 1.0f)) {
        fail(op, "beta1 and beta2 must be in [0, 1)");
    }
    if (!(std::isfinite(eps) && eps > 0.0f)) {
        fail(op, "epsilon must be finite and > 0");
    }
    if (!finite_at_least_zero(weight_decay)) {
        fail(op, "weight decay must be finite and >= 0");
    }
}

void run_adam(detail::OpId op, Tensor& parameter, const Tensor& gradient, Tensor& first_moment,
              Tensor& second_moment, float lr, std::int64_t step, float beta1, float beta2,
              float eps, float weight_decay, Execution execution) {
    const char* name = detail::op_name(op);
    const Tensor grad = check_parameter_and_gradient(parameter, gradient, name);
    check_updated(parameter, first_moment, name, "first moment");
    check_updated(parameter, second_moment, name, "second moment");
    if (first_moment.shares_storage(second_moment)) {
        fail(name, "the two moments must not share storage");
    }
    check_adam_hyperparameters(name, lr, step, beta1, beta2, eps, weight_decay);
    detail::OpArgs args{{grad}, {parameter, first_moment, second_moment}};
    args.alpha = lr;
    args.beta1 = beta1;
    args.beta2 = beta2;
    args.epsilon = eps;
    args.weight_decay = weight_decay;
    args.step = step;
    detail::dispatch(op, args, execution);
}

} // namespace

void sgd(Tensor& parameter, const Tensor& gradient, float learning_rate, float momentum,
         float weight_decay, Tensor* momentum_buffer, Execution execution) {
    const Tensor grad = check_parameter_and_gradient(parameter, gradient, "sgd");
    if (!finite_at_least_zero(learning_rate)) {
        fail("sgd", "learning rate must be finite and >= 0");
    }
    if (!(std::isfinite(momentum) && momentum >= 0.0f && momentum < 1.0f)) {
        fail("sgd", "momentum must be in [0, 1)");
    }
    if (!finite_at_least_zero(weight_decay)) {
        fail("sgd", "weight decay must be finite and >= 0");
    }
    if (momentum > 0.0f && momentum_buffer == nullptr) {
        fail("sgd", "momentum > 0 needs a momentum buffer");
    }
    if (momentum_buffer != nullptr) {
        check_updated(parameter, *momentum_buffer, "sgd", "momentum buffer");
    }
    detail::OpArgs args{{grad}, {parameter}};
    if (momentum > 0.0f) {
        args.outputs.push_back(*momentum_buffer);
    }
    args.alpha = learning_rate;
    args.momentum = momentum;
    args.weight_decay = weight_decay;
    detail::dispatch(detail::OpId::Sgd, args, execution);
}

void adam(Tensor& parameter, const Tensor& gradient, Tensor& first_moment, Tensor& second_moment,
          float learning_rate, std::int64_t step, float beta1, float beta2, float epsilon,
          float weight_decay, Execution execution) {
    run_adam(detail::OpId::Adam, parameter, gradient, first_moment, second_moment, learning_rate,
             step, beta1, beta2, epsilon, weight_decay, execution);
}

void adamw(Tensor& parameter, const Tensor& gradient, Tensor& first_moment, Tensor& second_moment,
           float learning_rate, std::int64_t step, float beta1, float beta2, float epsilon,
           float weight_decay, Execution execution) {
    run_adam(detail::OpId::AdamW, parameter, gradient, first_moment, second_moment, learning_rate,
             step, beta1, beta2, epsilon, weight_decay, execution);
}

} // namespace mensurflow

namespace mensurflow {

float clip_grad_norm(const std::vector<Tensor>& parameters, float max_norm, float norm_type,
                     bool error_if_nonfinite, Execution execution) {
    const bool infinity = std::isinf(norm_type) && norm_type > 0.0f;
    if (!infinity && !(norm_type >= 1.0f)) {
        throw std::invalid_argument("clip_grad_norm: norm_type must be >= 1 or infinity");
    }
    if (!(max_norm >= 0.0f)) {
        throw std::invalid_argument("clip_grad_norm: max_norm must be >= 0");
    }
    // The autograd states of the parameters with a gradient: the gradient slots themselves (not
    // copies of the tensors in them), so that a gradient no other tensor shares can be scaled in
    // place and a shared one replaced.
    std::vector<std::shared_ptr<detail::AutogradState>> states;
    for (const Tensor& p : parameters) {
        if (!p.defined()) {
            throw std::invalid_argument("clip_grad_norm: undefined parameter");
        }
        if (p.has_grad()) {
            states.push_back(detail::AutogradAccess::state(p));
        }
    }
    if (states.empty()) {
        return 0.0f;
    }
    // The total is the norm of the per-gradient norms, combined in double on the host.
    double total = 0.0;
    for (const auto& state : states) {
        const Tensor g = state->grad->contiguous();
        Tensor norm = Tensor::empty({}, DType::F32, g.device());
        detail::OpArgs args{{g}, {norm}};
        args.norm_type = norm_type;
        detail::dispatch(detail::OpId::GradientNorm, args, execution);
        const double value = norm.item<float>();
        if (infinity) {
            total = std::isnan(total) || std::isnan(value) ? std::nan("") : std::max(total, value);
        } else {
            total += std::pow(value, static_cast<double>(norm_type));
        }
    }
    if (!infinity) {
        total = std::pow(total, 1.0 / static_cast<double>(norm_type));
    }
    if (error_if_nonfinite && !std::isfinite(total)) {
        throw std::runtime_error("clip_grad_norm: the total norm of the gradients is not finite");
    }
    const double coefficient = static_cast<double>(max_norm) / (total + 1e-6);
    if (!(coefficient < 1.0) && !std::isnan(coefficient)) {
        return static_cast<float>(total);
    }
    for (const auto& state : states) {
        std::shared_ptr<Tensor>& slot = state->grad;
        // In place when nothing else refers to the gradient's memory (as torch steals a gradient
        // only when it holds the last reference); otherwise a scaled copy takes its place, so
        // tensors sharing the old gradient (add hands one tensor to both inputs) keep their values.
        const bool in_place = slot->is_contiguous() && detail::TensorAccess::owns_storage(*slot);
        const Tensor g = in_place ? *slot : slot->contiguous();
        Tensor scaled = in_place ? g : Tensor::empty(g.shape(), DType::F32, g.device());
        if (g.numel() > 0) {
            detail::OpArgs args{{g}, {scaled}};
            args.alpha = static_cast<float>(coefficient);
            detail::dispatch(detail::OpId::GradientScale, args, execution);
        }
        if (!in_place) {
            slot = std::make_shared<Tensor>(scaled);
        }
    }
    return static_cast<float>(total);
}

} // namespace mensurflow
