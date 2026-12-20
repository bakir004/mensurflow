// BLAS level 2 on CUDA through cuBLAS: matvec and gemv (cublasSgemv) and ger (cublasSger).
//
// cuBLAS is column-major; a row-major [rows, cols] matrix with row stride ld is the column-major
// cols x rows matrix with leading dimension ld, i.e. its transpose. So a view whose rows or whose
// columns are contiguous is read in place, with the operation flipped where needed, and a vector
// with a positive stride is passed with that increment. Only what cuBLAS cannot address (stride-0
// broadcasts, matrices strided in both dimensions, overlapping rows) is packed, with device-to-device
// copies on the same stream: nothing passes through the host. Outputs are contiguous.
#include "backends/cuda/level2.hpp"

#include "core/tensor_access.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace mensurflow::detail {

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA ") + what +
                                 " failed: " + cudaGetErrorString(status));
    }
}

void check(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuBLAS ") + what + " failed with status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

// cuBLAS takes sizes, strides and leading dimensions as int.
int to_int(std::int64_t value, const char* what) {
    if (value < 0 || value > INT_MAX) {
        throw std::invalid_argument(std::string("cuBLAS level 2: ") + what + " of " +
                                    std::to_string(value) + " exceeds INT_MAX");
    }
    return static_cast<int>(value);
}

constexpr std::size_t word = sizeof(float);

// The stream's handle stays in device-pointer mode for dot(); alpha and beta here are host values.
class HostScalars {
  public:
    explicit HostScalars(cublasHandle_t handle) : handle_(handle) {
        check(cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_HOST), "cublasSetPointerMode");
    }

    ~HostScalars() { cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_DEVICE); }

    HostScalars(const HostScalars&) = delete;
    HostScalars& operator=(const HostScalars&) = delete;

  private:
    cublasHandle_t handle_;
};

void copy_d2d(float* dst, const float* src, std::int64_t count, cudaStream_t stream) {
    check(cudaMemcpyAsync(dst, src, static_cast<std::size_t>(count) * word,
                          cudaMemcpyDeviceToDevice, stream),
          "cudaMemcpyAsync (device to device)");
}

// `height` runs of `width` words: run r is read from src + r * src_pitch and written to
// dst + r * dst_pitch (pitches in words; a pitch is at least the width, as CUDA requires).
void copy_runs(float* dst, std::int64_t dst_pitch, const float* src, std::int64_t src_pitch,
               std::int64_t width, std::int64_t height, cudaStream_t stream) {
    check(cudaMemcpy2DAsync(dst, static_cast<std::size_t>(dst_pitch) * word, src,
                            static_cast<std::size_t>(src_pitch) * word,
                            static_cast<std::size_t>(width) * word,
                            static_cast<std::size_t>(height), cudaMemcpyDeviceToDevice, stream),
          "cudaMemcpy2DAsync (device to device)");
}

// dst[0, n) = src[0], src[stride], src[2 stride], ... into contiguous dst. A broadcast (stride 0)
// copies its one value and then doubles the filled prefix: log2(n) copies.
void pack_vector(float* dst, const float* src, std::int64_t n, std::int64_t stride,
                 cudaStream_t stream) {
    if (n == 0) {
        return;
    }
    if (stride == 1 || n == 1) {
        copy_d2d(dst, src, n, stream);
    } else if (stride > 1) {
        copy_runs(dst, 1, src, stride, 1, n, stream);
    } else {
        copy_d2d(dst, src, 1, stream);
        for (std::int64_t filled = 1; filled < n; filled *= 2) {
            copy_d2d(dst + filled, dst, std::min(filled, n - filled), stream);
        }
    }
}

// A row-major copy of any 2-D view into contiguous dst [rows, cols].
void pack_matrix(float* dst, const Tensor& t, cudaStream_t stream) {
    const std::int64_t rows = t.size(0), cols = t.size(1);
    if (rows == 0 || cols == 0) {
        return;
    }
    const float* src = TensorAccess::data<float>(t);
    // A dimension of size 1 is never stepped along, so its stride does not matter.
    const std::int64_t rs = rows == 1 ? cols : t.strides()[0];
    const std::int64_t cs = cols == 1 ? 1 : t.strides()[1];
    if (cs == 1 && rs >= cols) {
        copy_runs(dst, cols, src, rs, cols, rows, stream); // whole rows, one copy
    } else if (rs == 0) {
        // Every row is the same: pack the first, then double the filled rows.
        pack_vector(dst, src, cols, cs, stream);
        for (std::int64_t filled = 1; filled < rows; filled *= 2) {
            copy_d2d(dst + filled * cols, dst, std::min(filled, rows - filled) * cols, stream);
        }
    } else if (cs == 0) {
        // Every column is the same: pack the first, then double the filled columns of all rows.
        copy_runs(dst, cols, src, rs, 1, rows, stream);
        for (std::int64_t filled = 1; filled < cols; filled *= 2) {
            copy_runs(dst + filled, cols, dst, cols, std::min(filled, cols - filled), rows, stream);
        }
    } else if (rows <= cols) {
        for (std::int64_t r = 0; r < rows; ++r) { // one strided gather per row
            copy_runs(dst + r * cols, 1, src + r * rs, cs, 1, cols, stream);
        }
    } else {
        for (std::int64_t c = 0; c < cols; ++c) { // one strided gather per column
            copy_runs(dst + c, cols, src + c * cs, rs, 1, rows, stream);
        }
    }
}

// A matrix as cuBLAS reads it: `data` is the column-major matrix with leading dimension `ld`,
// which is the view itself (column_major) or its transpose (a row-major view).
struct BlasMatrix {
    const float* data;
    bool column_major;
    int ld;
};

std::optional<BlasMatrix> in_place(const Tensor& t) {
    const std::int64_t rows = t.size(0), cols = t.size(1);
    const std::int64_t rs = t.strides()[0], cs = t.strides()[1];
    const float* data = TensorAccess::data<float>(t);
    if ((cols == 1 || cs == 1) && (rows == 1 || rs >= cols)) {
        return BlasMatrix{
            data, false,
            to_int(rows == 1 ? std::max<std::int64_t>(cols, 1) : rs, "a leading dimension")};
    }
    if ((rows == 1 || rs == 1) && (cols == 1 || cs >= rows)) {
        return BlasMatrix{
            data, true,
            to_int(cols == 1 ? std::max<std::int64_t>(rows, 1) : cs, "a leading dimension")};
    }
    return std::nullopt;
}

BlasMatrix matrix_operand(const Tensor& t, cudaStream_t stream, std::vector<Tensor>& keep) {
    if (const auto direct = in_place(t)) {
        return *direct;
    }
    keep.push_back(Tensor::empty(t.shape(), DType::F32, t.device()));
    float* packed = TensorAccess::data<float>(keep.back());
    pack_matrix(packed, t, stream);
    return {packed, false, to_int(std::max<std::int64_t>(t.size(1), 1), "a leading dimension")};
}

struct BlasVector {
    const float* data;
    int inc;
};

// cuBLAS rejects a zero increment, so a broadcast vector is packed.
BlasVector vector_operand(const Tensor& t, cudaStream_t stream, std::vector<Tensor>& keep) {
    const std::int64_t n = t.size(0), stride = t.strides()[0];
    if (stride > 0 || n == 1) {
        return {TensorAccess::data<float>(t),
                to_int(std::max<std::int64_t>(stride, 1), "a stride")};
    }
    keep.push_back(Tensor::empty({n}, DType::F32, t.device()));
    float* packed = TensorAccess::data<float>(keep.back());
    pack_vector(packed, TensorAccess::data<float>(t), n, stride, stream);
    return {packed, 1};
}

// out = alpha * op(a) x + beta * y; y is undefined when beta is 0 (the ops do not pass it).
std::vector<Tensor> gemv(const Tensor& a, bool transpose, const Tensor& x, const Tensor& y,
                         float alpha, float beta, const Tensor& out, cublasHandle_t handle,
                         cudaStream_t stream) {
    std::vector<Tensor> keep;
    try {
        HostScalars scalars(handle);
        const std::int64_t m = out.size(0), k = x.size(0);
        float* dst = TensorAccess::data<float>(out);
        const bool has_y = y.defined() && beta != 0.0f;
        if (has_y) {
            pack_vector(dst, TensorAccess::data<float>(y), m, y.strides()[0], stream);
        }
        if (k == 0) {
            // cuBLAS returns at once for an empty reduction and would leave y unscaled.
            if (has_y) {
                check(cublasSscal(handle, to_int(m, "a length"), &beta, dst, 1), "cublasSscal");
            } else {
                check(cudaMemsetAsync(dst, 0, out.nbytes(), stream), "cudaMemsetAsync");
            }
            return keep;
        }
        const BlasMatrix matrix = matrix_operand(a, stream, keep);
        const BlasVector vector = vector_operand(x, stream, keep);
        // The column-major matrix cuBLAS sees is a (column_major) or a^T; op(a) = a or a^T.
        const bool sees_transpose = !matrix.column_major;
        const cublasOperation_t op = sees_transpose != transpose ? CUBLAS_OP_T : CUBLAS_OP_N;
        const int rows = to_int(sees_transpose ? a.size(1) : a.size(0), "a matrix dimension");
        const int cols = to_int(sees_transpose ? a.size(0) : a.size(1), "a matrix dimension");
        const float applied_beta = has_y ? beta : 0.0f; // beta == 0: cuBLAS does not read dst
        check(cublasSgemv(handle, op, rows, cols, &alpha, matrix.data, matrix.ld, vector.data,
                          vector.inc, &applied_beta, dst, 1),
              "cublasSgemv");
    } catch (...) {
        cudaStreamSynchronize(stream); // queued copies may still read or write the workspace
        throw;
    }
    return keep;
}

} // namespace

std::vector<Tensor> cuda_matvec(const OpArgs& args, cublasHandle_t handle, cudaStream_t stream) {
    return gemv(args.inputs[0], false, args.inputs[1], Tensor{}, 1.0f, 0.0f, args.outputs[0],
                handle, stream);
}

std::vector<Tensor> cuda_gemv(const OpArgs& args, cublasHandle_t handle, cudaStream_t stream) {
    const bool has_y = args.inputs.size() > 2; // only when beta != 0
    return gemv(args.inputs[0], args.transpose, args.inputs[1], has_y ? args.inputs[2] : Tensor{},
                args.alpha, has_y ? args.beta : 0.0f, args.outputs[0], handle, stream);
}

// out = alpha x y^T + a. Row-major out [m, n] is the column-major n x m matrix out^T, and
// out^T = alpha y x^T + a^T is one cublasSger with x and y swapped.
std::vector<Tensor> cuda_ger(const OpArgs& args, cublasHandle_t handle, cudaStream_t stream) {
    std::vector<Tensor> keep;
    try {
        HostScalars scalars(handle);
        const Tensor& out = args.outputs[0];
        const std::int64_t m = out.size(0), n = out.size(1);
        float* dst = TensorAccess::data<float>(out);
        if (args.inputs.size() > 2) {
            pack_matrix(dst, args.inputs[2], stream);
        } else {
            check(cudaMemsetAsync(dst, 0, out.nbytes(), stream), "cudaMemsetAsync");
        }
        const BlasVector x = vector_operand(args.inputs[0], stream, keep);
        const BlasVector y = vector_operand(args.inputs[1], stream, keep);
        check(cublasSger(handle, to_int(n, "a matrix dimension"), to_int(m, "a matrix dimension"),
                         &args.alpha, y.data, y.inc, x.data, x.inc, dst,
                         to_int(n, "a leading dimension")),
              "cublasSger");
    } catch (...) {
        cudaStreamSynchronize(stream);
        throw;
    }
    return keep;
}

} // namespace mensurflow::detail
