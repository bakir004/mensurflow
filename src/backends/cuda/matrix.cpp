// Row-major GEMM via cuBLAS: C^T = B^T A^T. Arbitrary views pack on the device.
#include "backends/cuda/matrix.hpp"
#include "backends/matrix_batch.hpp"
#include "core/tensor_access.hpp"
#include <climits>
#include <optional>

namespace mensurflow::detail {
namespace {
void checked(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void checked(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("CUDA matrix cuBLAS status " + std::to_string(int(e)));
}
int dimension(std::int64_t x) {
    if (x < 0 || x > INT_MAX) throw std::invalid_argument("cuBLAS matrix dimension exceeds INT_MAX");
    return static_cast<int>(x);
}
// Copy any 2D view to row-major storage using device transfers only.
void pack_into(const Tensor& source, const Tensor& dest, cudaStream_t stream) {
    const auto rows = source.size(0), cols = source.size(1);
    const float* src = TensorAccess::data<float>(source);
    float* dst = TensorAccess::data<float>(dest);
    if (source.is_contiguous()) {
        checked(cudaMemcpyAsync(dst, src, dest.nbytes(), cudaMemcpyDeviceToDevice, stream));
        return;
    }
    if (source.strides()[1] == 1 && source.strides()[0] >= cols) {
        checked(cudaMemcpy2DAsync(dst, cols * sizeof(float), src, source.strides()[0] * sizeof(float),
                                 cols * sizeof(float), rows, cudaMemcpyDeviceToDevice, stream));
        return;
    }
    for (std::int64_t r = 0; r < rows; ++r) {
        const float* row = src + r * source.strides()[0];
        if (source.strides()[1] == 1) {
            checked(cudaMemcpyAsync(dst + r * cols, row, cols * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
        } else if (source.strides()[1] > 0) {
            checked(cudaMemcpy2DAsync(dst + r * cols, sizeof(float), row,
                source.strides()[1] * sizeof(float), sizeof(float), cols,
                cudaMemcpyDeviceToDevice, stream));
        } else {
            for (std::int64_t c = 0; c < cols; ++c)
                checked(cudaMemcpyAsync(dst + r * cols + c, row + c * source.strides()[1],
                                        sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
    }
}
struct Matrix { const float* data; cublasOperation_t transpose; int leading; };
std::optional<std::int64_t> batch_stride(const Tensor& t) {
    std::int64_t stride = 0, extent = 1;
    bool found = false;
    for (int d = t.dim() - 3; d >= 0; --d) {
        if (t.size(d) > 1) {
            if (!found) { stride = t.strides()[d]; found = true; }
            else if (t.strides()[d] != stride * extent) return {};
        }
        if (found) extent *= t.size(d);
    }
    return stride;
}
bool blas_layout(const Tensor& t) {
    return (t.strides()[1] == 1 && t.strides()[0] >= t.size(1)) ||
           (t.strides()[0] == 1 && t.strides()[1] >= t.size(0));
}
Matrix operand(const Tensor& t, cudaStream_t stream, std::vector<Tensor>& keep) {
    if (t.strides()[1] == 1 && t.strides()[0] >= t.size(1))
        return {TensorAccess::data<float>(t), CUBLAS_OP_N, dimension(t.strides()[0])};
    if (t.strides()[0] == 1 && t.strides()[1] >= t.size(0))
        return {TensorAccess::data<float>(t), CUBLAS_OP_T, dimension(t.strides()[1])};
    keep.push_back(Tensor::empty(t.shape(), DType::F32, t.device()));
    pack_into(t, keep.back(), stream);
    return {TensorAccess::data<float>(keep.back()), CUBLAS_OP_N, dimension(t.size(1))};
}
} // namespace

std::vector<Tensor> cuda_matrix(const OpArgs& args, cublasHandle_t handle, cudaStream_t stream) {
    std::vector<Tensor> keep;
    checked(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));
    try {
        // Regular flattened batches use one vendor call. Irregular broadcast patterns and
        // matrix strides retain the general per-matrix device-packing path below.
        const auto& output = args.outputs[0];
        const auto sa = batch_stride(args.inputs[0]), sb = batch_stride(args.inputs[1]);
        const Tensor first_a = batch_matrix(args.inputs[0], 0);
        const Tensor first_b = batch_matrix(args.inputs[1], 0);
        const bool has_initial = args.inputs.size() > 2 && args.beta != 0;
        if (output.dim() > 2 && first_a.size(1) > 0 && args.alpha != 0 && sa && sb &&
            blas_layout(first_a) && blas_layout(first_b) &&
            (!has_initial || args.inputs[2].is_contiguous())) {
            const int m = dimension(first_a.size(0)), n = dimension(first_b.size(1));
            const int k = dimension(first_a.size(1));
            const auto left = operand(first_a, stream, keep), right = operand(first_b, stream, keep);
            const auto count = output.numel() / (std::int64_t(m) * n);
            float* dst = TensorAccess::data<float>(output);
            const float beta = has_initial ? args.beta : 0;
            if (has_initial) checked(cudaMemcpyAsync(dst, TensorAccess::data<float>(args.inputs[2]),
                output.nbytes(), cudaMemcpyDeviceToDevice, stream));
            checked(cublasSgemmStridedBatched(handle, right.transpose, left.transpose, n, m, k,
                &args.alpha, right.data, right.leading, *sb, left.data, left.leading, *sa,
                &beta, dst, n, std::int64_t(m) * n, dimension(count)));
        } else {
        matrix_batches(args, [&](const Tensor& a, const Tensor& b, const Tensor& initial,
                                  const Tensor& out) {
            const int m = dimension(a.size(0)), k = dimension(a.size(1)), n = dimension(b.size(1));
            float* dst = TensorAccess::data<float>(out);
            const float beta = initial.defined() ? args.beta : 0.0f;
            if (beta != 0.0f) pack_into(initial, out, stream);
            if (k == 0 || args.alpha == 0.0f) {
                if (beta == 0.0f) checked(cudaMemsetAsync(dst, 0, out.nbytes(), stream));
                else checked(cublasSscal(handle, dimension(out.numel()), &beta, dst, 1));
                return;
            }
            const Matrix left = operand(a, stream, keep), right = operand(b, stream, keep);
            checked(cublasSgemm(handle, right.transpose, left.transpose, n, m, k, &args.alpha,
                                right.data, right.leading, left.data, left.leading, &beta, dst, n));
        });
        }
    } catch (...) {
        // Packing allocations must outlive any copies queued before an error.
        cudaStreamSynchronize(stream);
        cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE);
        throw;
    }
    checked(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE));
    return keep;
}
} // namespace mensurflow::detail
