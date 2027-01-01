// The reduction kernels the backends provide; the public ops (include/mensurflow/reduction.hpp) are these
// plus elementwise ops (var is a mean, a subtraction and a sum of squares).
#pragma once

#include <mensurflow/kernel.hpp>
#include <mensurflow/reduction.hpp>
#include <mensurflow/tensor.hpp>

namespace mensurflow {

// Every backend runs all of them, on every dtype the op takes (src/backends/kernels/reduce.h on the GPUs).
// sum_abs is sum |x| in one pass (asum, the 1-norm).
enum class ReduceOp { sum, prod, max, min, sum_squares, any, all, argmax, argmin, sum_abs };

const char* name_of(ReduceOp op);

// sum |x| over axes: one read of x (abs, then sum, would write and read |x| too). f32.
Tensor sum_of_abs(const Tensor& x, Axes axes = {}, bool keepdim = false, const Kernel& how = {});

} // namespace mensurflow
