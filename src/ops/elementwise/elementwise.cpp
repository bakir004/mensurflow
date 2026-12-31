// The elementwise controllers: one shared check-and-dispatch for unary and for binary ops, and the public
// functions, each one line over it.
#include "ops/elementwise/elementwise.hpp"

#include "backends/cpu/backend.hpp"
#include "backends/gpu.hpp"
#include "ops/ops.hpp"
#include "ops/tuned.hpp"
#include "tensor/tensor.hpp"

#include <cmath>
#include <string>

namespace mensurflow {

OpKind kind_of(UnaryOp op) {
    switch (op) {
#define MF_UNARY(code, name, kind, expression) \
    case UnaryOp::name:                        \
        return OpKind::kind;
#include "ops/elementwise/table.def"
    }
    return OpKind::F;
}

OpKind kind_of(BinaryOp op) {
    switch (op) {
#define MF_BINARY(code, name, kind, expression) \
    case BinaryOp::name:                        \
        return OpKind::kind;
#include "ops/elementwise/table.def"
    }
    return OpKind::F;
}

const char* name_of(UnaryOp op) {
    switch (op) {
#define MF_UNARY(code, name, kind, expression) \
    case UnaryOp::name:                        \
        return #name;
#include "ops/elementwise/table.def"
    }
    return "?";
}

const char* name_of(BinaryOp op) {
    switch (op) {
#define MF_BINARY(code, name, kind, expression) \
    case BinaryOp::name:                        \
        return #name;
#include "ops/elementwise/table.def"
    }
    return "?";
}

bool gpu_runs(OpKind kind, DType dtype) {
    return (kind == OpKind::F || kind == OpKind::N || kind == OpKind::A) && dtype == DType::f32;
}

static void require_kind(const char* op, const char* name, const Tensor& t, OpKind kind) {
    switch (kind) {
    case OpKind::F:
    case OpKind::FP:
        return require_dtype(op, name, t, {DType::f32});
    case OpKind::N:
        return require_dtype(op, name, t, {DType::f32, DType::i32, DType::i64});
    case OpKind::I:
        return require_dtype(op, name, t, {DType::i32, DType::i64});
    case OpKind::P:
    case OpKind::A:
        return require_defined(op, name, t);
    }
}

// The parameters an op's kernels read: the GPU's block and items only for the ops our map kernel runs.
static KernelUse use_of(OpKind kind) {
    return kind == OpKind::F || kind == OpKind::N || kind == OpKind::A ? gpu_use : cpu_simd_use;
}

// The dtype of an op's result: bool for comparisons and predicates, else the input's.
static DType result_dtype(OpKind kind, DType input) {
    return kind == OpKind::P || kind == OpKind::FP ? DType::boolean : input;
}

void unary_into(UnaryOp op, const Tensor& out, const Tensor& x, const Kernel& how, float a, float b) {
    if (how.device.kind == DeviceKind::cpu) {
        return cpu_unary(op, out, x, a, b, how);
    }
    if (!gpu_runs(kind_of(op), x.dtype)) {
        not_implemented(name_of(op), how.device);
    }
    gpu_unary(op, out, x, a, b, how);
}

void binary_into(BinaryOp op, const Tensor& out, const Tensor& x, const Tensor& y, const Kernel& how, float a, float b) {
    if (how.device.kind == DeviceKind::cpu) {
        return cpu_binary(op, out, x, y, a, b, how);
    }
    if (!gpu_runs(kind_of(op), x.dtype)) {
        not_implemented(name_of(op), how.device);
    }
    gpu_binary(op, out, x, y, a, b, how);
}

Tensor unary(UnaryOp op, const Tensor& x, const Kernel& how, float a, float b) {
    const char* name = name_of(op);
    require_kind(name, "x", x, kind_of(op));
    const TunedScope tuned(name, use_of(kind_of(op)), how, {x}, {},
                           [op, a, b](const std::vector<Tensor>& in, const Kernel& k) { unary(op, in[0], k, a, b); });
    Kernel k = tuned.how;
    k.device = op_device(name, k.device, {{"x", &x}});
    if (k.device.kind != DeviceKind::cpu && !gpu_runs(kind_of(op), x.dtype)) {
        not_implemented(name, k.device); // before allocating on the GPU
    }
    Tensor out = output_on(x.shape, result_dtype(kind_of(op), x.dtype), k.device);
    unary_into(op, out, x, k, a, b);
    return out;
}

Tensor binary(BinaryOp op, const Tensor& x, const Tensor& y, const Kernel& how, float a, float b) {
    const char* name = name_of(op);
    require_kind(name, "a", x, kind_of(op));
    require_kind(name, "b", y, kind_of(op));
    require_same_dtype(name, "a", x, "b", y);
    const TunedScope tuned(name, use_of(kind_of(op)), how, {x, y}, {},
                           [op, a, b](const std::vector<Tensor>& in, const Kernel& k) { binary(op, in[0], in[1], k, a, b); });
    Kernel k = tuned.how;
    k.device = op_device(name, k.device, {{"a", &x}, {"b", &y}});
    if (k.device.kind != DeviceKind::cpu && !gpu_runs(kind_of(op), x.dtype)) {
        not_implemented(name, k.device);
    }
    Tensor out = output_on(broadcast_shapes(name, x.shape, y.shape), result_dtype(kind_of(op), x.dtype), k.device);
    binary_into(op, out, x, y, k, a, b);
    return out;
}

// ---- arithmetic ----

Tensor add(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::add, a, b, how); }
Tensor sub(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::sub, a, b, how); }
Tensor mul(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::mul, a, b, how); }
Tensor div(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::div, a, b, how); }
Tensor maximum(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::maximum, a, b, how); }
Tensor minimum(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::minimum, a, b, how); }
Tensor remainder(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::remainder, a, b, how); }
Tensor fmod(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::fmod, a, b, how); }
Tensor floor_div(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::floor_div, a, b, how); }
Tensor neg(const Tensor& x, Kernel how) { return unary(UnaryOp::neg, x, how); }
Tensor abs(const Tensor& x, Kernel how) { return unary(UnaryOp::abs, x, how); }
Tensor sign(const Tensor& x, Kernel how) { return unary(UnaryOp::sign, x, how); }
Tensor square(const Tensor& x, Kernel how) { return unary(UnaryOp::square, x, how); }
Tensor copy(const Tensor& x, Kernel how) { return unary(UnaryOp::copy, x, how); }

Tensor clamp(const Tensor& x, float lower, float upper, Kernel how) {
    if (!(lower <= upper)) {
        op_error("clamp", "lower (" + std::to_string(lower) + ") must not exceed upper (" + std::to_string(upper) + ")");
    }
    return unary(UnaryOp::clamp, x, how, lower, upper);
}

Tensor axpy(float alpha, const Tensor& x, const Tensor& y, Kernel how) {
    const TunedScope tuned("axpy", gpu_use, how, {x, y}, {},
                           [alpha](const std::vector<Tensor>& in, const Kernel& k) { axpy(alpha, in[0], in[1], k); });
    return binary(BinaryOp::axpby, x, y, tuned.how, alpha, 1.0f);
}

Tensor bias_add(const Tensor& x, const Tensor& bias, Kernel how) {
    require_defined("bias_add", "x", x);
    require_defined("bias_add", "bias", bias);
    if (rank(x) != 2 || rank(bias) != 1 || bias.shape[0] != x.shape[1]) {
        op_error("bias_add", "needs x [batch, features] and bias [features], got " + shape_text(x.shape) + " and " +
                                 shape_text(bias.shape));
    }
    const TunedScope tuned("bias_add", gpu_use, how, {x, bias}, {},
                           [](const std::vector<Tensor>& in, const Kernel& k) { bias_add(in[0], in[1], k); });
    return binary(BinaryOp::add, x, bias, tuned.how);
}

Tensor add_n(const std::vector<Tensor>& inputs, Kernel how) {
    if (inputs.empty()) {
        op_error("add_n", "needs at least one input");
    }
    for (size_t i = 1; i < inputs.size(); ++i) {
        require_defined("add_n", "an input", inputs[i]);
        if (inputs[i].shape != inputs[0].shape) {
            op_error("add_n", "input " + std::to_string(i) + " has shape " + shape_text(inputs[i].shape) +
                                  ", input 0 has " + shape_text(inputs[0].shape));
        }
    }
    const TunedScope tuned("add_n", gpu_use, how, inputs, {{"count", int64_t(inputs.size()), false}},
                           [](const std::vector<Tensor>& in, const Kernel& k) { add_n(in, k); });
    how = tuned.how;
    if (inputs.size() == 1) {
        return copy(inputs[0], how);
    }
    Tensor sum = add(inputs[0], inputs[1], how);
    for (size_t i = 2; i < inputs.size(); ++i) {
        sum = add(sum, inputs[i], how);
    }
    return sum;
}

// ---- math ----

Tensor pow(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::pow, a, b, how); }
Tensor atan2(const Tensor& y, const Tensor& x, Kernel how) { return binary(BinaryOp::atan2, y, x, how); }
Tensor reciprocal(const Tensor& x, Kernel how) { return unary(UnaryOp::reciprocal, x, how); }
Tensor sqrt(const Tensor& x, Kernel how) { return unary(UnaryOp::sqrt, x, how); }
Tensor rsqrt(const Tensor& x, Kernel how) { return unary(UnaryOp::rsqrt, x, how); }
Tensor exp(const Tensor& x, Kernel how) { return unary(UnaryOp::exp, x, how); }
Tensor expm1(const Tensor& x, Kernel how) { return unary(UnaryOp::expm1, x, how); }
Tensor log(const Tensor& x, Kernel how) { return unary(UnaryOp::log, x, how); }
Tensor log1p(const Tensor& x, Kernel how) { return unary(UnaryOp::log1p, x, how); }
Tensor log2(const Tensor& x, Kernel how) { return unary(UnaryOp::log2, x, how); }
Tensor log10(const Tensor& x, Kernel how) { return unary(UnaryOp::log10, x, how); }
Tensor sin(const Tensor& x, Kernel how) { return unary(UnaryOp::sin, x, how); }
Tensor cos(const Tensor& x, Kernel how) { return unary(UnaryOp::cos, x, how); }
Tensor tan(const Tensor& x, Kernel how) { return unary(UnaryOp::tan, x, how); }
Tensor asin(const Tensor& x, Kernel how) { return unary(UnaryOp::asin, x, how); }
Tensor acos(const Tensor& x, Kernel how) { return unary(UnaryOp::acos, x, how); }
Tensor atan(const Tensor& x, Kernel how) { return unary(UnaryOp::atan, x, how); }
Tensor sinh(const Tensor& x, Kernel how) { return unary(UnaryOp::sinh, x, how); }
Tensor cosh(const Tensor& x, Kernel how) { return unary(UnaryOp::cosh, x, how); }
Tensor tanh(const Tensor& x, Kernel how) { return unary(UnaryOp::tanh, x, how); }
Tensor asinh(const Tensor& x, Kernel how) { return unary(UnaryOp::asinh, x, how); }
Tensor acosh(const Tensor& x, Kernel how) { return unary(UnaryOp::acosh, x, how); }
Tensor atanh(const Tensor& x, Kernel how) { return unary(UnaryOp::atanh, x, how); }
Tensor erf(const Tensor& x, Kernel how) { return unary(UnaryOp::erf, x, how); }
Tensor floor(const Tensor& x, Kernel how) { return unary(UnaryOp::floor, x, how); }
Tensor ceil(const Tensor& x, Kernel how) { return unary(UnaryOp::ceil, x, how); }
Tensor trunc(const Tensor& x, Kernel how) { return unary(UnaryOp::trunc, x, how); }
Tensor round(const Tensor& x, Kernel how) { return unary(UnaryOp::round, x, how); }

// ---- activations ----

static void require_finite(const char* op, const char* name, float value) {
    if (!std::isfinite(value)) {
        op_error(op, std::string(name) + " must be finite, got " + std::to_string(value));
    }
}

Tensor relu(const Tensor& x, Kernel how) { return unary(UnaryOp::relu, x, how); }
Tensor relu6(const Tensor& x, Kernel how) { return unary(UnaryOp::relu6, x, how); }
Tensor sigmoid(const Tensor& x, Kernel how) { return unary(UnaryOp::sigmoid, x, how); }
Tensor leaky_relu(const Tensor& x, float negative_slope, Kernel how) {
    return unary(UnaryOp::leaky_relu, x, how, negative_slope);
}
Tensor elu(const Tensor& x, float alpha, Kernel how) { return unary(UnaryOp::elu, x, how, alpha); }
Tensor selu(const Tensor& x, Kernel how) { return unary(UnaryOp::selu, x, how); }
Tensor celu(const Tensor& x, float alpha, Kernel how) {
    require_finite("celu", "alpha", alpha);
    if (alpha <= 0) {
        op_error("celu", "alpha must be positive, got " + std::to_string(alpha));
    }
    return unary(UnaryOp::celu, x, how, alpha);
}
Tensor gelu(const Tensor& x, bool approximate, Kernel how) { return unary(UnaryOp::gelu, x, how, approximate ? 1.0f : 0.0f); }
Tensor silu(const Tensor& x, Kernel how) { return unary(UnaryOp::silu, x, how); }
Tensor mish(const Tensor& x, Kernel how) { return unary(UnaryOp::mish, x, how); }
Tensor softplus(const Tensor& x, float beta, float threshold, Kernel how) {
    require_finite("softplus", "beta", beta);
    require_finite("softplus", "threshold", threshold);
    if (beta <= 0) {
        op_error("softplus", "beta must be positive, got " + std::to_string(beta));
    }
    return unary(UnaryOp::softplus, x, how, beta, threshold);
}
Tensor softsign(const Tensor& x, Kernel how) { return unary(UnaryOp::softsign, x, how); }
Tensor hardsigmoid(const Tensor& x, Kernel how) { return unary(UnaryOp::hardsigmoid, x, how); }
Tensor hardswish(const Tensor& x, Kernel how) { return unary(UnaryOp::hardswish, x, how); }
Tensor hardtanh(const Tensor& x, float lower, float upper, Kernel how) {
    if (!(lower < upper)) {
        op_error("hardtanh", "lower (" + std::to_string(lower) + ") must be below upper (" + std::to_string(upper) + ")");
    }
    return unary(UnaryOp::hardtanh, x, how, lower, upper);
}
static void require_lambda(const char* op, float lambda) {
    require_finite(op, "lambda", lambda);
    if (lambda < 0) {
        op_error(op, "lambda must not be negative, got " + std::to_string(lambda));
    }
}
Tensor hardshrink(const Tensor& x, float lambda, Kernel how) {
    require_lambda("hardshrink", lambda);
    return unary(UnaryOp::hardshrink, x, how, lambda);
}
Tensor softshrink(const Tensor& x, float lambda, Kernel how) {
    require_lambda("softshrink", lambda);
    return unary(UnaryOp::softshrink, x, how, lambda);
}
Tensor thresholded_relu(const Tensor& x, float threshold, Kernel how) {
    require_finite("thresholded_relu", "threshold", threshold);
    return unary(UnaryOp::thresholded_relu, x, how, threshold);
}
Tensor squared_relu(const Tensor& x, Kernel how) { return unary(UnaryOp::squared_relu, x, how); }

Tensor prelu(const Tensor& x, const Tensor& weight, Kernel how) {
    require_defined("prelu", "x", x);
    require_defined("prelu", "weight", weight);
    if (numel(weight) == 1) {
        Tensor w = weight; // one slope: a 0-d view, which broadcasts everywhere
        w.shape = {};
        w.strides = {};
        return binary(BinaryOp::prelu, x, w, how);
    }
    if (rank(weight) != 1 || rank(x) < 2 || weight.shape[0] != x.shape[1]) {
        op_error("prelu", "weight must have one element or one per channel (x's dimension 1); x has shape " +
                              shape_text(x.shape) + ", weight " + shape_text(weight.shape));
    }
    Tensor w = weight; // [C] as [C, 1, ..., 1], so it lines up with dimension 1
    w.shape.assign(size_t(rank(x) - 1), 1);
    w.strides.assign(size_t(rank(x) - 1), 0);
    w.shape[0] = weight.shape[0];
    w.strides[0] = weight.strides[0];
    return binary(BinaryOp::prelu, x, w, how);
}

// ---- comparisons and logic ----

Tensor eq(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::eq, a, b, how); }
Tensor ne(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::ne, a, b, how); }
Tensor lt(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::lt, a, b, how); }
Tensor le(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::le, a, b, how); }
Tensor gt(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::gt, a, b, how); }
Tensor ge(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::ge, a, b, how); }
Tensor isnan(const Tensor& x, Kernel how) { return unary(UnaryOp::isnan, x, how); }
Tensor isinf(const Tensor& x, Kernel how) { return unary(UnaryOp::isinf, x, how); }
Tensor logical_and(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::logical_and, a, b, how); }
Tensor logical_or(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::logical_or, a, b, how); }
Tensor logical_xor(const Tensor& a, const Tensor& b, Kernel how) { return binary(BinaryOp::logical_xor, a, b, how); }
Tensor logical_not(const Tensor& x, Kernel how) { return unary(UnaryOp::logical_not, x, how); }

Tensor where(const Tensor& condition, const Tensor& x, const Tensor& y, Kernel how) {
    require_dtype("where", "condition", condition, {DType::boolean});
    require_defined("where", "x", x);
    require_defined("where", "y", y);
    require_same_dtype("where", "x", x, "y", y);
    const Shape shape = broadcast_shapes("where", broadcast_shapes("where", condition.shape, x.shape), y.shape);
    const TunedScope tuned("where", cpu_simd_use, how, {condition, x, y}, {},
                           [](const std::vector<Tensor>& in, const Kernel& k) { where(in[0], in[1], in[2], k); });
    Kernel k = tuned.how;
    k.device = op_device("where", k.device, {{"condition", &condition}, {"x", &x}, {"y", &y}});
    if (k.device.kind != DeviceKind::cpu) {
        not_implemented("where", k.device);
    }
    Tensor out = empty(shape, x.dtype);
    cpu_where(out, condition, x, y, k);
    return out;
}

// ---- bits: on bool, the logical ops ----

Tensor bitwise_and(const Tensor& a, const Tensor& b, Kernel how) {
    return a.dtype == DType::boolean && b.dtype == DType::boolean ? logical_and(a, b, how)
                                                                  : binary(BinaryOp::bitwise_and, a, b, how);
}
Tensor bitwise_or(const Tensor& a, const Tensor& b, Kernel how) {
    return a.dtype == DType::boolean && b.dtype == DType::boolean ? logical_or(a, b, how)
                                                                  : binary(BinaryOp::bitwise_or, a, b, how);
}
Tensor bitwise_xor(const Tensor& a, const Tensor& b, Kernel how) {
    return a.dtype == DType::boolean && b.dtype == DType::boolean ? logical_xor(a, b, how)
                                                                  : binary(BinaryOp::bitwise_xor, a, b, how);
}
Tensor bitwise_not(const Tensor& x, Kernel how) {
    return x.dtype == DType::boolean ? logical_not(x, how) : unary(UnaryOp::bitwise_not, x, how);
}
Tensor shift_left(const Tensor& x, const Tensor& count, Kernel how) { return binary(BinaryOp::shift_left, x, count, how); }
Tensor shift_right(const Tensor& x, const Tensor& count, Kernel how) { return binary(BinaryOp::shift_right, x, count, how); }

// ---- conversion ----

Tensor cast(const Tensor& x, DType dtype, Kernel how) {
    require_defined("cast", "x", x);
    dtype_name(dtype); // throws for a value that is not a dtype
    const TunedScope tuned("cast", cpu_simd_use, how, {x}, {{"to", int64_t(dtype), false}},
                           [dtype](const std::vector<Tensor>& in, const Kernel& k) { cast(in[0], dtype, k); });
    Kernel k = tuned.how;
    k.device = op_device("cast", k.device, {{"x", &x}});
    if (k.device.kind != DeviceKind::cpu) {
        not_implemented("cast", k.device);
    }
    Tensor out = empty(x.shape, dtype);
    cpu_cast(out, x, k);
    return out;
}

} // namespace mensurflow
