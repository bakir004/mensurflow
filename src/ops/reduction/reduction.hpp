// The reduction kernels the backends provide; the public ops (include/mensurflow/reduction.hpp) are these
// plus elementwise ops (var is a mean, a subtraction and a sum of squares).
#pragma once

namespace mensurflow {

// The GPU reduce kernels run the first five on f32; the CPU runs all of them.
enum class ReduceOp { sum, prod, max, min, sum_squares, any, all, argmax, argmin };

const char* name_of(ReduceOp op);
inline bool gpu_reduces(ReduceOp op) { return int(op) <= int(ReduceOp::sum_squares); }

} // namespace mensurflow
