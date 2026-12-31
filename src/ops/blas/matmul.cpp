#include "blas.hpp"

namespace mensurflow {

// gemm with alpha = 1, beta = 0 and no transposes, checked under its own name so errors say "matmul".
Tensor matmul(const Tensor& a, const Tensor& b, MatmulKernel how) { return gemm_call("matmul", a, b, nullptr, {}, how); }

} // namespace mensurflow
