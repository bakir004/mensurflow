// BLAS level 1 on top of elementwise ops and reductions.
#include <mensurflow/blas/level1.hpp>
#include <mensurflow/elementwise.hpp>
#include <mensurflow/reduction.hpp>

#include "ops/elementwise/elementwise.hpp"
#include "ops/ops.hpp"
#include "ops/reduction/reduction.hpp"
#include "ops/tuned.hpp"
#include "tensor/tensor.hpp"

namespace mensurflow {

Tensor scal(float alpha, const Tensor& x, Kernel how) {
    const TunedScope tuned("scal", gpu_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { scal(alpha, in[0], k); });
    how = tuned.how;
    require_dtype("scal", "x", x, {DType::f32});
    return unary(UnaryOp::affine, x, how, alpha, 0);
}

Tensor asum(const Tensor& x, Kernel how) {
    const TunedScope tuned("asum", gpu_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { asum(in[0], k); });
    how = tuned.how;
    require_dtype("asum", "x", x, {DType::f32});
    return sum_of_abs(x, {}, false, how);
}

Tensor nrm2(const Tensor& x, Kernel how) {
    const TunedScope tuned("nrm2", gpu_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { nrm2(in[0], k); });
    how = tuned.how;
    require_dtype("nrm2", "x", x, {DType::f32});
    return norm(x, 2, {}, false, how);
}

} // namespace mensurflow
