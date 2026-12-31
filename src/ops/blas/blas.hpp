// The internal part of the BLAS group: the checks every BLAS controller shares. The public part is
// include/mensurflow/blas/<op>.hpp, one header per op.
//
// Each public function is a controller. It checks everything that can be checked from the arguments alone
// (shapes, ranks, parameters, the device), throws std::invalid_argument naming the function and the
// problem, picks the device, and only then calls a backend.
#pragma once

#include <mensurflow/blas/dot.hpp>
#include <mensurflow/blas/gemm.hpp>
#include <mensurflow/blas/matmul.hpp>

#include "ops/ops.hpp"
#include "ops/parameters.hpp"
#include "tuning/tuning.hpp"

#include <initializer_list>
#include <span>
#include <string>
#include <vector>

namespace mensurflow {

[[noreturn]] inline void blas_error(const char* op, const std::string& problem) { op_error(op, problem); }

// The argument has storage (is not a default-constructed Tensor), is f32 and has `rank` dimensions.
void require_rank(const char* op, const char* argument, const Tensor& t, int rank);

// ---- gemm and matmul ----

// The whole of gemm, with errors named after `op`, so matmul can share it.
Tensor gemm_call(const char* op, const Tensor& a, const Tensor& b, const Tensor* c, const GemmParams& what,
                 GemmKernel how);

} // namespace mensurflow
