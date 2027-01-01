// BLAS level 2 and the batched GEMM, as gemm calls on reshaped views.
#include <mensurflow/blas/level2.hpp>
#include <mensurflow/movement.hpp>

#include "backends/cuda/backend.hpp"
#include "backends/gpu.hpp"
#if MENSURFLOW_HAS_METAL
#include "backends/metal/backend.hpp"
#endif
#if MENSURFLOW_HAS_VULKAN
#include "backends/vulkan/backend.hpp"
#endif
#include "ops/elementwise/elementwise.hpp"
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
    const Device device = op_device("gemv", how.device, {{"A", &a}, {"x", &x}, {"y", y}});
    // Vulkan's gemm shader would compute 64 columns for one; on Metal the kernel beats MPS up to 4096².
    if (device.kind == DeviceKind::vulkan || device.kind == DeviceKind::metal) {
        return gpu_gemv(a, what.trans_a, x, y, what.alpha, what.beta, device);
    }
    if (device.kind == DeviceKind::cuda && n > 0 && x.strides[0] > 0) { // cuBLAS; n = 0 goes through gemm
        const Tensor yc = y ? contiguous(*y) : Tensor{};
        return cuda_gemv(a, what.trans_a, x, y ? &yc : nullptr, what.alpha, what.beta, device);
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
    const Device device = op_device("ger", how.device, {{"x", &x}, {"y", &y}, {"A", &a}});
    // One pass over A. (cublasSger updates A in place: a copy of A first, then a second pass.)
    if (device.kind == DeviceKind::vulkan || device.kind == DeviceKind::metal || device.kind == DeviceKind::cuda) {
        return gpu_ger(alpha, x, y, a, device);
    }
    return gemm(column(x), row(y), &a, {.alpha = alpha, .beta = 1}, how);
}

// One call of the vendor's batched gemm (MPS, cuBLAS) or of our gemm shader over a grid of batches (Vulkan),
// on packed copies of A and B when they are views; beta·C is then added in one elementwise pass.
static Tensor gpu_batched(const Tensor& a, const Tensor& b, const Tensor* c, const GemmParams& what, GemmKernel how,
                          Device device) {
    const int64_t m = what.trans_a ? a.shape[2] : a.shape[1], k = what.trans_a ? a.shape[1] : a.shape[2];
    const int64_t kb = what.trans_b ? b.shape[2] : b.shape[1], n = what.trans_b ? b.shape[1] : b.shape[2];
    if (k != kb) {
        op_error("gemm_strided_batched", "op(A) is " + std::to_string(m) + " x " + std::to_string(k) + " but op(B) is " +
                                             std::to_string(kb) + " x " + std::to_string(n));
    }
    if (c) {
        require_shape("gemm_strided_batched", "C", *c, {a.shape[0], m, n});
    } else if (what.beta != 0) {
        op_error("gemm_strided_batched", "beta = " + std::to_string(what.beta) + " but there is no C to scale; pass C or set beta = 0");
    }
    how.device = device;
    const Tensor pa = contiguous(a), pb = contiguous(b);
    const GemmParams product = {.alpha = what.alpha, .beta = 0, .trans_a = what.trans_a, .trans_b = what.trans_b};
    Tensor out;
    switch (device.kind) {
    case DeviceKind::metal:
#if MENSURFLOW_HAS_METAL
        out = metal_gemm_batched(pa, pb, product, how);
        break;
#endif
    case DeviceKind::vulkan:
#if MENSURFLOW_HAS_VULKAN
        out = vulkan_gemm_batched(pa, pb, product, how);
        break;
#endif
    case DeviceKind::cuda:
        out = cuda_gemm_batched(pa, pb, product, how);
        break;
    default:
        not_implemented("gemm_strided_batched", device);
    }
    if (c && what.beta != 0) {
        Kernel k2;
        k2.device = device;
        out = binary(BinaryOp::axpby, out, *c, k2, 1, what.beta);
    }
    return out;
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
    const Device device = op_device("gemm_strided_batched", how.device, {{"A", &a}, {"B", &b}, {"C", c}});
    if (device.kind != DeviceKind::cpu) {
        return gpu_batched(a, b, c, what, how, device);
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
