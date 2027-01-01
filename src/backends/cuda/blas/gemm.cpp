// gemm on CUDA: out = alpha·op(A)·op(B) + beta·C, through cublasSgemm.
//
// cuBLAS is column-major and we are row-major. A row-major matrix read as column-major is its transpose,
// so we ask cuBLAS for outᵀ = op(B)ᵀ·op(A)ᵀ: the operands swap places, and each one's transpose flag is
// what it is for us. Its column-major result is our row-major out.
#include "backends/cuda/backend.hpp"
#include "backends/cuda/context.hpp"
#include "runtime/memory.hpp"
#include "runtime/stream.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>
#include <vector>

namespace mensurflow {

// A matrix as cuBLAS reads it (row-major for us, column-major for it): `rows` × `cols`, `ld` elements
// from one row to the next, and whether to transpose it.
struct BlasOperand {
    const Tensor* source; // the tensor whose storage holds it, from element `first`
    int64_t first;
    int64_t rows, cols, ld;
    bool transposed;
};

// cuBLAS reads a matrix whose rows (or columns) are contiguous. Any other view would have to be gathered
// first, which on the host would mean moving it: so it is rejected, with the fix.
[[noreturn]] static void odd_view(const char* name, const Tensor& x, Device device) {
    std::string strides;
    for (int64_t s : x.strides) {
        strides += (strides.empty() ? "" : ", ") + std::to_string(s);
    }
    throw std::invalid_argument(std::string("mensurflow: gemm on ") + mensurflow::name(device) + ": " + name +
                                " is a view with strides (" + strides +
                                "), and cuBLAS reads a matrix only with contiguous rows or columns. Make it contiguous "
                                "first, x = mf::contiguous(x) (a copy on the same GPU), or run on vulkan");
}

// op(X) for a 2-d view X. Same rules as on Metal: a row-major view is read as it is, a column-major one as
// its source with the flag flipped.
static BlasOperand operand(const char* name, const Tensor& x, bool trans, Device device) {
    const int64_t r = x.shape[0], c = x.shape[1];
    const int64_t s0 = r == 1 ? c : x.strides[0]; // the stride of a size-1 dimension never matters
    const int64_t s1 = c == 1 ? 1 : x.strides[1];
    if (s1 == 1 && s0 >= c) {
        return {&x, x.offset, r, c, s0, trans};
    }
    const int64_t t1 = c == 1 ? r : x.strides[1];
    if (s0 == 1 && t1 >= r) {
        return {&x, x.offset, c, r, t1, !trans};
    }
    odd_view(name, x, device);
}

// The operand on this device: its storage's copy from element `first`.
static const float* on_device(const CudaContext& ctx, const BlasOperand& m) {
    return static_cast<const float*>(device_buffer(*m.source, cuda(ctx.index))) + m.first;
}

static void check_int(int64_t v) {
    if (v > INT_MAX) {
        throw std::invalid_argument("mensurflow: gemm: cuBLAS takes sizes and strides up to 2^31 - 1, not " +
                                    std::to_string(v));
    }
}

// out = C (a [n] row repeated for every row, or an [m, n] view), copied on the GPU, so cuBLAS can then
// compute out = alpha·op(A)·op(B) + beta·out in place.
static void copy_start(CudaContext& ctx, Device device, const Tensor& c, float* out, int64_t m, int64_t n) {
    const size_t row_bytes = size_t(n) * sizeof(float);
    if (rank(c) == 1) {
        if (n > 1 && c.strides[0] != 1) {
            odd_view("c", c, device);
        }
        const float* row = cuda_first(ctx, c);
        for (int64_t i = 0; i < m; ++i) {
            cuda_check(ctx, ctx.cuda->cudaMemcpy(out + i * n, row, row_bytes, cuda_device_to_device), "cudaMemcpy");
        }
        return;
    }
    const BlasOperand from = operand("c", c, false, device);
    const float* source = on_device(ctx, from);
    if (!from.transposed) { // row-major: one 2-d copy, row by row
        cuda_check(ctx,
                   ctx.cuda->cudaMemcpy2D(out, row_bytes, source, size_t(from.ld) * sizeof(float), row_bytes,
                                          size_t(m), cuda_device_to_device),
                   "cudaMemcpy2D");
        return;
    }
    // Column-major C is, for cuBLAS, an m × n matrix with leading dimension ld; out is n × m: transpose it.
    check_int(from.ld);
    const float one = 1, zero = 0;
    cublas_check(ctx,
                 ctx.cuda->cublasSgeam(ctx.blas, cublas_op_t, cublas_op_n, int(n), int(m), &one, source, int(from.ld),
                                       &zero, out, int(n), out, int(n)),
                 "cublasSgeam");
}

// A GPU tensor of zeros, set on the GPU.
static Tensor gpu_zeros(CudaContext& ctx, Device device, Shape shape) {
    Tensor z = device_empty(std::move(shape), device);
    cuda_check(ctx, ctx.cuda->cudaMemset(cuda_first(ctx, z), 0, size_t(numel(z)) * sizeof(float)), "cudaMemset");
    return z;
}

Tensor cuda_gemm(const Tensor& a, const Tensor& b, const Tensor* c, const GemmParams& what, const GemmKernel& how) {
    const int64_t m = what.trans_a ? a.shape[1] : a.shape[0];
    const int64_t k = what.trans_a ? a.shape[0] : a.shape[1];
    const int64_t n = what.trans_b ? b.shape[0] : b.shape[1];
    const Device device = how.device;
    Tensor out = device_empty({m, n}, device); // stays on this GPU until something reads it
    if (m == 0 || n == 0) {
        return out;
    }
    const bool use_c = c && what.beta != 0; // with beta = 0, C is not read (BLAS: even NaNs do not matter)

    CudaContext& ctx = cuda_context(device.index);
    std::lock_guard<std::mutex> guard(ctx.lock);
    cuda_check(ctx, ctx.cuda->cudaSetDevice(ctx.index), "cudaSetDevice");
    // k = 0 has no product: multiply [m, 1] by [1, n] zeros instead, which adds exactly 0 to beta·C.
    Tensor zeros_a, zeros_b;
    BlasOperand op_a, op_b;
    if (k == 0) {
        zeros_a = gpu_zeros(ctx, device, {m, 1});
        zeros_b = gpu_zeros(ctx, device, {1, n});
        op_a = {&zeros_a, 0, m, 1, 1, false};
        op_b = {&zeros_b, 0, 1, n, n, false};
    } else {
        op_a = operand("a", a, what.trans_a, device);
        op_b = operand("b", b, what.trans_b, device);
    }
    for (int64_t v : {m, n, k, op_a.ld, op_b.ld}) {
        check_int(v);
    }
    float* dout = cuda_first(ctx, out);
    if (use_c) {
        copy_start(ctx, device, *c, dout, m, n);
    }
    const float alpha = what.alpha, beta = use_c ? what.beta : 0.0f;

    // outᵀ (n × m, column-major) = op(B)ᵀ (n × k) · op(A)ᵀ (k × m).
    cublas_check(ctx,
                 ctx.cuda->cublasSgemm(ctx.blas, op_b.transposed ? cublas_op_t : cublas_op_n,
                                       op_a.transposed ? cublas_op_t : cublas_op_n, int(n), int(m),
                                       int(std::max<int64_t>(k, 1)), &alpha, on_device(ctx, op_b), int(op_b.ld),
                                       on_device(ctx, op_a), int(op_a.ld), &beta, dout, int(n)),
                 "cublasSgemm");
    count_work(device, 1, 1, 0); // queued on the default stream; reading out on the host waits for it
    return out;
}

Tensor cuda_gemm_batched(const Tensor& a, const Tensor& b, const GemmParams& what, const GemmKernel& how) {
    const int64_t batch = a.shape[0], ra = a.shape[1], ca = a.shape[2], rb = b.shape[1], cb = b.shape[2];
    const int64_t m = what.trans_a ? ca : ra, k = what.trans_a ? ra : ca, n = what.trans_b ? rb : cb;
    const Device device = how.device;
    CudaContext& ctx = cuda_context(device.index);
    std::lock_guard<std::mutex> guard(ctx.lock);
    cuda_check(ctx, ctx.cuda->cudaSetDevice(ctx.index), "cudaSetDevice");
    Tensor out = device_empty({batch, m, n}, device);
    if (batch == 0 || m == 0 || n == 0) {
        return out;
    }
    if (k == 0) { // no product: alpha·0
        return gpu_zeros(ctx, device, {batch, m, n});
    }
    for (int64_t v : {m, n, k, batch, ca, cb}) {
        check_int(v);
    }
    const float alpha = what.alpha, beta = 0;
    // Each outᵀ (n × m, column-major) = op(B)ᵀ · op(A)ᵀ, as in cuda_gemm; matrix i is i·(rows·cols) elements on.
    cublas_check(ctx,
                 ctx.cuda->cublasSgemmStridedBatched(
                     ctx.blas, what.trans_b ? cublas_op_t : cublas_op_n, what.trans_a ? cublas_op_t : cublas_op_n,
                     int(n), int(m), int(k), &alpha, cuda_first(ctx, b), int(cb), (long long)(rb * cb),
                     cuda_first(ctx, a), int(ca), (long long)(ra * ca), &beta, cuda_first(ctx, out), int(n),
                     (long long)(m * n), int(batch)),
                 "cublasSgemmStridedBatched");
    count_work(device, 1, 1, 0);
    return out;
}

Tensor cuda_gemv(const Tensor& a, bool trans_a, const Tensor& x, const Tensor* y, float alpha, float beta, Device device) {
    const int64_t m = trans_a ? a.shape[1] : a.shape[0], n = trans_a ? a.shape[0] : a.shape[1];
    CudaContext& ctx = cuda_context(device.index);
    std::lock_guard<std::mutex> guard(ctx.lock);
    cuda_check(ctx, ctx.cuda->cudaSetDevice(ctx.index), "cudaSetDevice");
    Tensor out = device_empty({m}, device);
    if (m == 0) {
        return out;
    }
    float* dout = cuda_first(ctx, out);
    const bool use_y = y && beta != 0;
    if (use_y) { // cuBLAS computes out = alpha·op(A)·x + beta·out in place: out starts as y (contiguous)
        cuda_check(ctx, ctx.cuda->cudaMemcpy(dout, cuda_first(ctx, *y), size_t(m) * sizeof(float), cuda_device_to_device),
                   "cudaMemcpy");
    }
    // A (row-major, rows contiguous) read column-major is Aᵀ: op(A)·x is Aᵀᵀ·x (OP_T) and Aᵀ·x is OP_N. A view
    // with contiguous columns is the row-major transpose of its source: the flag flips.
    const BlasOperand op = operand("a", a, trans_a, device); // rows × cols row-major, then transposed if flagged
    for (int64_t v : {op.rows, op.cols, op.ld, x.strides[0]}) {
        check_int(v);
    }
    const float zero = 0, b = use_y ? beta : zero;
    cublas_check(ctx,
                 ctx.cuda->cublasSgemv(ctx.blas, op.transposed ? cublas_op_n : cublas_op_t, int(op.cols), int(op.rows),
                                       &alpha, on_device(ctx, op), int(op.ld), cuda_first(ctx, x), int(x.strides[0]), &b,
                                       dout, 1),
                 "cublasSgemv");
    count_work(device, 1, 1, 0);
    return out;
}

} // namespace mensurflow
