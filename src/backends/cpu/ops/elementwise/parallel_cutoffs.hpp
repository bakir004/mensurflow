// Internal CPU elementwise scheduling policy. This does not change Tensor dispatch.
#pragma once

#include <cstddef>
#include <cstdint>

namespace mensurflow::cpu {

enum class ElementwiseOp {
    eq,
    ne,
    lt,
    le,
    gt,
    ge,
    where,
    add,
    sub,
    mul,
    div,
    pow,
    minimum,
    maximum,
    axpy,
    bias_add,
    neg,
    abs,
    square,
    relu,
    leaky_relu,
    gelu,
    gelu_tanh,
    silu,
    elu,
    softplus,
    sqrt,
    exp,
    sigmoid,
    log,
    rsqrt,
    tanh,
    sin,
    cos,
    reciprocal,
    clamp,
    cast,
    erf,
    floor,
    ceil,
    round,
    trunc,
    sign,
    log1p,
    expm1,
    log2,
    log10,
    tan,
    sinh,
    cosh,
    asin,
    acos,
    atan,
    asinh,
    acosh,
    atanh,
    atan2,
    remainder,
    fmod,
    floor_div,
    isnan,
    isinf,
    logical_and,
    logical_or,
    logical_xor,
    logical_not,
    hardswish,
    hardsigmoid,
    relu6,
    squared_relu,
    add_n,
    bucketize,
    searchsorted,
    hardtanh,
    prelu,
    selu,
    celu,
    mish,
    softsign,
    hardshrink,
    softshrink,
    thresholded_relu,
    bitwise_and,
    bitwise_or,
    bitwise_xor,
    bitwise_not,
    shift_left,
    shift_right,
    count
};

struct ElementwiseParallelPolicy {
    ElementwiseOp op;
    const char* name;
    std::int64_t default_cutoff;
};

// Independent defaults. Lowered where the repeated 2026-11-29 crossover sweep on a 2-core i5
// found a stable win (docs/benchmarks/aldin-i5-6300u-2026-11-29.md). A cutoff above 32768 must
// also hold on a many-core machine, where serial is up to 10x slower: those were capped at the
// 12-core Ryzen 9 5900X crossover (never below 32768), see "Check on 12 cores" in that file.
inline constexpr ElementwiseParallelPolicy elementwise_parallel_policies[] = {
    {ElementwiseOp::eq, "eq", 32768},
    {ElementwiseOp::ne, "ne", 32768},
    {ElementwiseOp::lt, "lt", 32768},
    {ElementwiseOp::le, "le", 32768},
    {ElementwiseOp::gt, "gt", 32768},
    {ElementwiseOp::ge, "ge", 32768},
    {ElementwiseOp::where, "where", 32768},
    {ElementwiseOp::add, "add", 32768},
    {ElementwiseOp::sub, "sub", 32768},
    {ElementwiseOp::mul, "mul", 32768},
    {ElementwiseOp::div, "div", 32768},
    {ElementwiseOp::pow, "pow", 16383},
    {ElementwiseOp::minimum, "minimum", 32768},
    {ElementwiseOp::maximum, "maximum", 32768},
    {ElementwiseOp::axpy, "axpy", 32768},
    {ElementwiseOp::bias_add, "bias_add", 32768},
    {ElementwiseOp::neg, "neg", 32768},
    {ElementwiseOp::abs, "abs", 32768},
    {ElementwiseOp::square, "square", 32768},
    {ElementwiseOp::relu, "relu", 32768},
    {ElementwiseOp::leaky_relu, "leaky_relu", 131071},
    {ElementwiseOp::gelu, "gelu", 32768},
    {ElementwiseOp::gelu_tanh, "gelu_tanh", 32768},
    {ElementwiseOp::silu, "silu", 4095},
    {ElementwiseOp::elu, "elu", 16383},
    {ElementwiseOp::softplus, "softplus", 4095},
    {ElementwiseOp::sqrt, "sqrt", 32768},
    {ElementwiseOp::exp, "exp", 32767},
    {ElementwiseOp::sigmoid, "sigmoid", 32767},
    {ElementwiseOp::log, "log", 32767},
    {ElementwiseOp::rsqrt, "rsqrt", 131071},
    {ElementwiseOp::tanh, "tanh", 32768},
    {ElementwiseOp::sin, "sin", 32768},
    {ElementwiseOp::cos, "cos", 16383},
    {ElementwiseOp::reciprocal, "reciprocal", 32768},
    {ElementwiseOp::clamp, "clamp", 32768},
    {ElementwiseOp::cast, "cast", 32768},
    {ElementwiseOp::erf, "erf", 32768},
    {ElementwiseOp::floor, "floor", 131071},
    {ElementwiseOp::ceil, "ceil", 131071},
    {ElementwiseOp::round, "round", 32768},
    {ElementwiseOp::trunc, "trunc", 131071},
    {ElementwiseOp::sign, "sign", 32768},
    {ElementwiseOp::log1p, "log1p", 32768},
    {ElementwiseOp::expm1, "expm1", 32767},
    {ElementwiseOp::log2, "log2", 32768},
    {ElementwiseOp::log10, "log10", 32768},
    {ElementwiseOp::tan, "tan", 32768},
    {ElementwiseOp::sinh, "sinh", 32768},
    {ElementwiseOp::cosh, "cosh", 32768},
    {ElementwiseOp::asin, "asin", 4095},
    {ElementwiseOp::acos, "acos", 16383},
    {ElementwiseOp::atan, "atan", 16383},
    {ElementwiseOp::asinh, "asinh", 32768},
    {ElementwiseOp::acosh, "acosh", 16383},
    {ElementwiseOp::atanh, "atanh", 32767},
    {ElementwiseOp::atan2, "atan2", 32767},
    {ElementwiseOp::remainder, "remainder", 32768},
    {ElementwiseOp::fmod, "fmod", 65535},
    {ElementwiseOp::floor_div, "floor_div", 32767},
    {ElementwiseOp::isnan, "isnan", 32768},
    {ElementwiseOp::isinf, "isinf", 32768},
    {ElementwiseOp::logical_and, "logical_and", 32768},
    {ElementwiseOp::logical_or, "logical_or", 32768},
    {ElementwiseOp::logical_xor, "logical_xor", 32768},
    {ElementwiseOp::logical_not, "logical_not", 32768},
    {ElementwiseOp::hardswish, "hardswish", 32768},
    {ElementwiseOp::hardsigmoid, "hardsigmoid", 32768},
    {ElementwiseOp::relu6, "relu6", 32768},
    {ElementwiseOp::squared_relu, "squared_relu", 1048575},
    {ElementwiseOp::add_n, "add_n", 32768},
    {ElementwiseOp::bucketize, "bucketize", 32768},
    {ElementwiseOp::searchsorted, "searchsorted", 32768},
    {ElementwiseOp::hardtanh, "hardtanh", 32768},
    {ElementwiseOp::prelu, "prelu", 32768},
    {ElementwiseOp::selu, "selu", 32768},
    {ElementwiseOp::celu, "celu", 32768},
    {ElementwiseOp::mish, "mish", 32768},
    {ElementwiseOp::softsign, "softsign", 32768},
    {ElementwiseOp::hardshrink, "hardshrink", 32768},
    {ElementwiseOp::softshrink, "softshrink", 32768},
    {ElementwiseOp::thresholded_relu, "thresholded_relu", 32768},
    {ElementwiseOp::bitwise_and, "bitwise_and", 32768},
    {ElementwiseOp::bitwise_or, "bitwise_or", 32768},
    {ElementwiseOp::bitwise_xor, "bitwise_xor", 32768},
    {ElementwiseOp::bitwise_not, "bitwise_not", 32768},
    {ElementwiseOp::shift_left, "shift_left", 32768},
    {ElementwiseOp::shift_right, "shift_right", 32768}};

inline constexpr std::size_t elementwise_op_count = static_cast<std::size_t>(ElementwiseOp::count);
static_assert(sizeof(elementwise_parallel_policies) / sizeof(ElementwiseParallelPolicy) ==
              elementwise_op_count);
static_assert([] {
    for (std::size_t i = 0; i < elementwise_op_count; ++i) {
        if (static_cast<std::size_t>(elementwise_parallel_policies[i].op) != i ||
            elementwise_parallel_policies[i].default_cutoff < 0) {
            return false;
        }
    }
    return true;
}(), "cutoff table must have one nonnegative entry for every operation, in enum order");

// Parallel iff n > cutoff. Zero enables the parallel branch for every nonempty input;
// INT64_MAX keeps every input on the serial branch. Without OpenMP all kernels remain serial.
std::int64_t elementwise_parallel_cutoff(ElementwiseOp op);

// Internal measurement hook, shared by the library and benchmarks. Overrides affect only this
// operation in the current process. Negative cutoffs and invalid operation IDs throw.
// Each kernel snapshots its cutoff once before entering its OpenMP region. Atomic updates avoid
// races, but configure before timing so concurrent changes do not mix scheduling policies.
void set_elementwise_parallel_cutoff(ElementwiseOp op, std::int64_t cutoff);

} // namespace mensurflow::cpu
