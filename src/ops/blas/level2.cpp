// BLAS level 2 and the batched GEMM, as gemm calls on reshaped views.
#include <mensurflow/blas/level2.hpp>
#include <mensurflow/movement.hpp>

#include "ops/ops.hpp"
#include "tensor/tensor.hpp"

#include <string>

namespace mensurflow {

// A vector as a matrix of one column ([n, 1]) or one row ([1, n]), packed first (a strided view of a
// vector would be a strided matrix, which the vendor libraries don't take).
static Tensor column(const Tensor& v) { return reshape(contiguous(v), {numel(v), 1}); }
static Tensor row(const Tensor& v) { return reshape(contiguous(v), {1, numel(v)}); }

static void require_vector(const char* op, const char* name, const Tensor& t, int64_t size) {
    require_dtype(op, name, t, {DType::f32});
    if (rank(t) != 1 || (size >= 0 && t.shape[0] != size)) {
        op_error(op, std::string(name) + " must be a vector" + (size >= 0 ? " of " + std::to_string(size) : "") +
                         ", got shape " + shape_text(t.shape));
    }
}

Tensor gemv(const Tensor& a, const Tensor& x, const Tensor* y, GemmParams what, GemmKernel how) {
    require_dtype("gemv", "A", a, {DType::f32});
    if (rank(a) != 2) {
        op_error("gemv", "A must be a matrix, got shape " + shape_text(a.shape));
    }
    const int64_t m = what.trans_a ? a.shape[1] : a.shape[0], n = what.trans_a ? a.shape[0] : a.shape[1];
    require_vector("gemv", "x", x, n);
    if (y) {
        require_vector("gemv", "y", *y, m);
    }
    what.trans_b = false;
    const Tensor c = y ? column(*y) : Tensor{};
    return reshape(gemm(a, column(x), y ? &c : nullptr, what, how), {m});
}

Tensor matvec(const Tensor& a, const Tensor& x, GemmKernel how) { return gemv(a, x, nullptr, {}, how); }

Tensor ger(float alpha, const Tensor& x, const Tensor& y, const Tensor& a, GemmKernel how) {
    require_vector("ger", "x", x, -1);
    require_vector("ger", "y", y, -1);
    require_shape("ger", "A", a, {x.shape[0], y.shape[0]});
    return gemm(column(x), row(y), &a, {.alpha = alpha, .beta = 1}, how);
}

Tensor gemm_strided_batched(const Tensor& a, const Tensor& b, const Tensor* c, GemmParams what, GemmKernel how) {
    if (rank(a) != 3 || rank(b) != 3 || a.shape[0] != b.shape[0]) {
        op_error("gemm_strided_batched", "takes A and B of shape [batch, ., .] with one batch, got " + shape_text(a.shape) +
                                             " and " + shape_text(b.shape));
    }
    const int64_t batch = a.shape[0];
    if (c && (rank(*c) != 3 || c->shape[0] != batch)) {
        op_error("gemm_strided_batched", "C must be [batch, m, n], got " + shape_text(c->shape));
    }
    std::vector<Tensor> products;
    for (int64_t i = 0; i < batch; ++i) {
        const Tensor ci = c ? contiguous(select(*c, 0, i)) : Tensor{};
        products.push_back(gemm(contiguous(select(a, 0, i)), contiguous(select(b, 0, i)), c ? &ci : nullptr, what, how));
    }
    if (batch == 0) {
        const int64_t m = what.trans_a ? a.shape[2] : a.shape[1], n = what.trans_b ? b.shape[1] : b.shape[2];
        return output_on({0, m, n}, DType::f32, how.device.kind == DeviceKind::automatic ? cpu() : how.device);
    }
    return stack(products, 0);
}

} // namespace mensurflow
