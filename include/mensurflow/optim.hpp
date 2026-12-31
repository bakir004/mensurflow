// Optimizer steps, as in torch.optim, built from elementwise ops so they run on every device. Each replaces
// the tensors it updates (parameter, moments, momentum buffer) with new ones; the old values are not changed.
// The controllers are src/ops/optim/.
#pragma once

#include <mensurflow/kernel.hpp>
#include <mensurflow/tensor.hpp>

#include <cstdint>
#include <vector>

namespace mensurflow {

// p -= lr * g, with g = gradient + weight_decay * p and, with momentum, buf = momentum * buf + g, g = buf.
// momentum_buffer starts undefined (Tensor{}) and is filled on the first step.
void sgd(Tensor& parameter, const Tensor& gradient, float lr, float momentum = 0, float weight_decay = 0,
         Tensor* momentum_buffer = nullptr, Kernel how = {});

// Adam, step >= 1 counting from 1; the moments start as zeros of the parameter's shape. weight_decay is
// added to the gradient (L2); adamw decays the parameter directly (decoupled).
void adam(Tensor& parameter, const Tensor& gradient, Tensor& first_moment, Tensor& second_moment, float lr, int64_t step,
          float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-8f, float weight_decay = 0, Kernel how = {});
void adamw(Tensor& parameter, const Tensor& gradient, Tensor& first_moment, Tensor& second_moment, float lr, int64_t step,
           float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-8f, float weight_decay = 0.01f, Kernel how = {});

// Scales the gradients down so their joint norm (the norm of their norms) is at most max_norm, and returns
// that norm before clipping. Reads one number per gradient back to the host.
float clip_grad_norm(std::vector<Tensor>& gradients, float max_norm, float norm_type = 2, Kernel how = {});

} // namespace mensurflow
