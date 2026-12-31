// The reduction kernels the backends provide; the public ops (include/mensurflow/reduction.hpp) are these
// plus elementwise ops (var is a mean, a subtraction and a sum of squares).
#pragma once

namespace mensurflow {

// Every backend runs all of them, on every dtype the op takes (src/backends/kernels/reduce.h on the GPUs).
enum class ReduceOp { sum, prod, max, min, sum_squares, any, all, argmax, argmin };

const char* name_of(ReduceOp op);

} // namespace mensurflow
