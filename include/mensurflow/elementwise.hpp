// Elementwise ops. Their controllers are src/ops/elementwise/elementwise.cpp; every op is one line of
// src/ops/elementwise/table.def, which each backend turns into its kernel.
//
// Every op returns a new contiguous tensor on the device it ran on (`how.device`, or where the inputs
// are: ops never move values). Inputs may be views (transposes, slices, broadcasts) and are read in
// place. Binary inputs must have the same dtype (ops never convert: use cast) and their shapes broadcast
// as in NumPy: aligned from the right, each size equal or 1. A 0-d tensor (mf::scalar(2)) broadcasts to
// any shape. Float math follows IEEE 754 (x / 0 is inf or NaN); integer division by 0 gives 0.
//
// Dtypes: math and activations take f32. Arithmetic (add ... clamp) takes f32, i32 and i64. Comparisons
// and logic take any dtype and return bool. Bitwise ops and shifts take i32, i64 and bool.
// Devices: the CPU runs everything; the GPUs (metal, vulkan, cuda) run the f32 math, activations and
// arithmetic. The rest raises "no kernel" on a GPU: move the inputs with to(x, cpu()) first.
#pragma once

#include <mensurflow/device.hpp>
#include <mensurflow/kernel.hpp>
#include <mensurflow/tensor.hpp>

#include <vector>

namespace mensurflow {

// ---- arithmetic: f32, i32, i64 ----
Tensor add(const Tensor& a, const Tensor& b, Kernel how = {});
Tensor sub(const Tensor& a, const Tensor& b, Kernel how = {});
Tensor mul(const Tensor& a, const Tensor& b, Kernel how = {}); // elementwise, not the matrix product
Tensor div(const Tensor& a, const Tensor& b, Kernel how = {}); // integers: truncated toward zero
Tensor maximum(const Tensor& a, const Tensor& b, Kernel how = {}); // NaN if either is NaN
Tensor minimum(const Tensor& a, const Tensor& b, Kernel how = {});
Tensor remainder(const Tensor& a, const Tensor& b, Kernel how = {}); // the sign of b (Python's %)
Tensor fmod(const Tensor& a, const Tensor& b, Kernel how = {});      // the sign of a (C's fmod)
Tensor floor_div(const Tensor& a, const Tensor& b, Kernel how = {}); // rounded toward -infinity
Tensor neg(const Tensor& x, Kernel how = {});
Tensor abs(const Tensor& x, Kernel how = {});
Tensor sign(const Tensor& x, Kernel how = {}); // -1, 0 or 1; NaN stays NaN, -0 stays -0
Tensor square(const Tensor& x, Kernel how = {});
Tensor clamp(const Tensor& x, float lower, float upper, Kernel how = {}); // lower <= upper
Tensor copy(const Tensor& x, Kernel how = {}); // a new contiguous tensor with x's values, on x's device

// alpha*x + y and the bias of a linear layer, x [batch, features] + bias [features]. f32.
Tensor axpy(float alpha, const Tensor& x, const Tensor& y, Kernel how = {});
Tensor bias_add(const Tensor& x, const Tensor& bias, Kernel how = {});
// The sum of tensors of the same shape and dtype; at least one.
Tensor add_n(const std::vector<Tensor>& inputs, Kernel how = {});

// ---- math: f32 ----
Tensor pow(const Tensor& a, const Tensor& b, Kernel how = {});
Tensor atan2(const Tensor& y, const Tensor& x, Kernel how = {}); // the angle of (x, y)
Tensor reciprocal(const Tensor& x, Kernel how = {});
Tensor sqrt(const Tensor& x, Kernel how = {});
Tensor rsqrt(const Tensor& x, Kernel how = {});
Tensor exp(const Tensor& x, Kernel how = {});
Tensor expm1(const Tensor& x, Kernel how = {});
Tensor log(const Tensor& x, Kernel how = {});
Tensor log1p(const Tensor& x, Kernel how = {});
Tensor log2(const Tensor& x, Kernel how = {});
Tensor log10(const Tensor& x, Kernel how = {});
Tensor sin(const Tensor& x, Kernel how = {});
Tensor cos(const Tensor& x, Kernel how = {});
Tensor tan(const Tensor& x, Kernel how = {});
Tensor asin(const Tensor& x, Kernel how = {});
Tensor acos(const Tensor& x, Kernel how = {});
Tensor atan(const Tensor& x, Kernel how = {});
Tensor sinh(const Tensor& x, Kernel how = {});
Tensor cosh(const Tensor& x, Kernel how = {});
Tensor tanh(const Tensor& x, Kernel how = {});
Tensor asinh(const Tensor& x, Kernel how = {});
Tensor acosh(const Tensor& x, Kernel how = {});
Tensor atanh(const Tensor& x, Kernel how = {});
Tensor erf(const Tensor& x, Kernel how = {});
Tensor floor(const Tensor& x, Kernel how = {});
Tensor ceil(const Tensor& x, Kernel how = {});
Tensor trunc(const Tensor& x, Kernel how = {});
Tensor round(const Tensor& x, Kernel how = {}); // to nearest, ties to even

// ---- activations: f32 ----
Tensor relu(const Tensor& x, Kernel how = {}); // also i32 and i64; NaN stays NaN
Tensor relu6(const Tensor& x, Kernel how = {});
Tensor sigmoid(const Tensor& x, Kernel how = {}); // without overflow: -inf -> 0, +inf -> 1
Tensor leaky_relu(const Tensor& x, float negative_slope = 0.01f, Kernel how = {});
Tensor elu(const Tensor& x, float alpha = 1.0f, Kernel how = {});
Tensor selu(const Tensor& x, Kernel how = {});
Tensor celu(const Tensor& x, float alpha = 1.0f, Kernel how = {}); // alpha > 0
Tensor gelu(const Tensor& x, bool approximate = false, Kernel how = {}); // approximate: the tanh form
Tensor silu(const Tensor& x, Kernel how = {});
Tensor mish(const Tensor& x, Kernel how = {});
// log(1 + exp(beta*x)) / beta, and x where beta*x > threshold. beta > 0.
Tensor softplus(const Tensor& x, float beta = 1.0f, float threshold = 20.0f, Kernel how = {});
Tensor softsign(const Tensor& x, Kernel how = {});
Tensor hardsigmoid(const Tensor& x, Kernel how = {});
Tensor hardswish(const Tensor& x, Kernel how = {});
Tensor hardtanh(const Tensor& x, float lower = -1.0f, float upper = 1.0f, Kernel how = {}); // lower < upper
Tensor hardshrink(const Tensor& x, float lambda = 0.5f, Kernel how = {});                  // lambda >= 0
Tensor softshrink(const Tensor& x, float lambda = 0.5f, Kernel how = {});
Tensor thresholded_relu(const Tensor& x, float threshold = 1.0f, Kernel how = {});
Tensor squared_relu(const Tensor& x, Kernel how = {});
// x where x > 0, else weight * x. weight has one element, or one per channel (x's dimension 1).
Tensor prelu(const Tensor& x, const Tensor& weight, Kernel how = {});

// ---- comparisons and logic: any dtype in, bool out; CPU ----
Tensor eq(const Tensor& a, const Tensor& b, Kernel how = {});
Tensor ne(const Tensor& a, const Tensor& b, Kernel how = {}); // true when either is NaN
Tensor lt(const Tensor& a, const Tensor& b, Kernel how = {});
Tensor le(const Tensor& a, const Tensor& b, Kernel how = {});
Tensor gt(const Tensor& a, const Tensor& b, Kernel how = {});
Tensor ge(const Tensor& a, const Tensor& b, Kernel how = {});
Tensor isnan(const Tensor& x, Kernel how = {}); // f32
Tensor isinf(const Tensor& x, Kernel how = {}); // f32
Tensor logical_and(const Tensor& a, const Tensor& b, Kernel how = {}); // nonzero is true
Tensor logical_or(const Tensor& a, const Tensor& b, Kernel how = {});
Tensor logical_xor(const Tensor& a, const Tensor& b, Kernel how = {});
Tensor logical_not(const Tensor& x, Kernel how = {});
// x where condition (bool) is true, else y; x and y of one dtype. All three broadcast.
Tensor where(const Tensor& condition, const Tensor& x, const Tensor& y, Kernel how = {});

// ---- bits: i32, i64 and bool (where they are the logical ops); CPU ----
Tensor bitwise_and(const Tensor& a, const Tensor& b, Kernel how = {});
Tensor bitwise_or(const Tensor& a, const Tensor& b, Kernel how = {});
Tensor bitwise_xor(const Tensor& a, const Tensor& b, Kernel how = {});
Tensor bitwise_not(const Tensor& x, Kernel how = {});
// Shifts by `count`; a count outside [0, width) gives 0 to the left and the sign (0 or -1) to the right.
Tensor shift_left(const Tensor& x, const Tensor& count, Kernel how = {});
Tensor shift_right(const Tensor& x, const Tensor& count, Kernel how = {}); // arithmetic: keeps the sign

// ---- conversion; CPU ----
// The values as another dtype: to bool, nonzero; f32 to an integer, truncated toward zero, with NaN, the
// infinities and values out of range giving the integer's minimum. Always a new tensor.
Tensor cast(const Tensor& x, DType dtype, Kernel how = {});

} // namespace mensurflow
