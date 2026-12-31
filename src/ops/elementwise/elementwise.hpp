// The internal part of the elementwise group: the ops of table.def as enums, which the controllers
// (elementwise.cpp) pass to the backends. The public part is include/mensurflow/elementwise.hpp.
#pragma once

#include <mensurflow/elementwise.hpp>

namespace mensurflow {

enum class UnaryOp : int {
#define MF_UNARY(code, name, kind, expression) name = code,
#include "ops/elementwise/table.def"
};

enum class BinaryOp : int {
#define MF_BINARY(code, name, kind, expression) name = code,
#include "ops/elementwise/table.def"
};

// The dtypes an op takes (see table.def).
enum class OpKind { F, N, I, P, FP, A };

OpKind kind_of(UnaryOp op);
OpKind kind_of(BinaryOp op);
const char* name_of(UnaryOp op);
const char* name_of(BinaryOp op);

// Whether the GPU kernels run this op: F, N and A ops on f32.
bool gpu_runs(OpKind kind, DType dtype);

// The controllers every public elementwise function calls: they check the dtypes and shapes, choose the
// device and call its backend. a and b are the op's float parameters (table.def).
Tensor unary(UnaryOp op, const Tensor& x, const Kernel& how, float a = 0, float b = 0);
Tensor binary(BinaryOp op, const Tensor& x, const Tensor& y, const Kernel& how, float a = 0, float b = 0);

// For other ops' controllers, which have checked everything: runs op into `out` (a tensor made by
// output_on on how.device, or a view into one, of the right dtype), the inputs broadcast to out's shape.
// How movement ops are built: concat is a copy of each input into a slice of the output.
void unary_into(UnaryOp op, const Tensor& out, const Tensor& x, const Kernel& how, float a = 0, float b = 0);
void binary_into(BinaryOp op, const Tensor& out, const Tensor& x, const Tensor& y, const Kernel& how, float a = 0,
                 float b = 0);

} // namespace mensurflow
