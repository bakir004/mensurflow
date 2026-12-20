// BLAS level 1 on CUDA through cuBLAS: dot (cublasSdot), asum (cublasSasum), nrm2 (cublasSnrm2),
// scal (x packed into the output, then cublasSscal in place) and copy (one device-to-device copy,
// or pack.cpp's device-side packing for a view that is not contiguous).
//
// A vector with a positive stride is passed to cuBLAS with that increment, so slices with a step
// and offsets are read in place. A broadcast (stride 0) is packed on the device first: cuBLAS
// rejects a zero increment in its level-2 calls and does not document it for level 1. Nothing
// passes through the host. The reductions write their result to device memory (the stream's handle
// is in device-pointer mode), so reading it is the only wait. cuBLAS's nrm2 scales its sums so
// that the squares neither overflow nor underflow.
#include "backends/cuda/level1.hpp"
#include "backends/cuda/pack.hpp"

#include "core/tensor_access.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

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

// cuBLAS takes lengths and increments as int.
int to_int(std::int64_t value, const char* what) {
    if (value < 0 || value > INT_MAX) {
        throw std::invalid_argument(std::string("cuBLAS level 1: ") + what + " of " +
                                    std::to_string(value) + " exceeds INT_MAX");
    }
    return static_cast<int>(value);
}

// scal's alpha is a host value; the stream's handle stays in device-pointer mode for the
// reductions, so switch for the one call and always switch back.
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

struct BlasVector {
    const float* data;
    int inc;
};

// A 1-D view as cuBLAS reads it: in place with its stride, or packed when it is a broadcast.
BlasVector vector_operand(const Tensor& t, cudaStream_t stream, std::vector<Tensor>& keep) {
    const std::int64_t n = t.size(0), stride = t.strides()[0];
    if (stride > 0 || n == 1) {
        return {TensorAccess::data<float>(t),
                to_int(std::max<std::int64_t>(stride, 1), "a stride")};
    }
    keep.push_back(Tensor::empty({n}, DType::F32, t.device()));
    float* packed = TensorAccess::data<float>(keep.back());
    cuda::pack_vector(packed, TensorAccess::data<float>(t), n, stride, stream);
    return {packed, 1};
}

// asum and nrm2: `reduce` (cublasSasum or cublasSnrm2) over x into the 0-d output, in
// device-pointer mode.
template <typename Reduction>
std::vector<Tensor> reduce(const OpArgs& args, cudaStream_t stream, cublasHandle_t handle,
                           Reduction reduce, const char* what) {
    std::vector<Tensor> keep;
    try {
        const Tensor& x = args.inputs[0];
        const int n = to_int(x.size(0), "a vector length");
        const BlasVector v = vector_operand(x, stream, keep);
        check(reduce(handle, n, v.data, v.inc, TensorAccess::data<float>(args.outputs[0])), what);
    } catch (...) {
        cudaStreamSynchronize(stream); // queued copies may still read or write the workspace
        throw;
    }
    return keep;
}

// A view's dimensions with the size-1 ones dropped and neighbours merged where the outer one steps
// exactly over the inner one, outermost first. A contiguous view becomes one dimension of stride 1.
struct Dims {
    std::vector<std::int64_t> sizes, strides;
};

Dims merged_dims(const Tensor& t) {
    Dims out;
    for (int d = 0; d < t.dim(); ++d) {
        const std::int64_t size = t.size(d), stride = t.strides()[d];
        if (size == 1) {
            continue;
        }
        if (!out.sizes.empty() && out.strides.back() == stride * size) {
            out.sizes.back() *= size;
            out.strides.back() = stride;
        } else {
            out.sizes.push_back(size);
            out.strides.push_back(stride);
        }
    }
    if (out.sizes.empty()) { // a single element
        out.sizes.push_back(1);
        out.strides.push_back(1);
    }
    return out;
}

} // namespace

std::vector<Tensor> cuda_dot(const OpArgs& args, cublasHandle_t handle, cudaStream_t stream) {
    std::vector<Tensor> keep;
    try {
        const int n = to_int(args.inputs[0].size(0), "a vector length");
        const BlasVector x = vector_operand(args.inputs[0], stream, keep);
        const BlasVector y = vector_operand(args.inputs[1], stream, keep);
        check(cublasSdot(handle, n, x.data, x.inc, y.data, y.inc,
                         TensorAccess::data<float>(args.outputs[0])),
              "cublasSdot");
    } catch (...) {
        cudaStreamSynchronize(stream);
        throw;
    }
    return keep;
}

std::vector<Tensor> cuda_asum(const OpArgs& args, cublasHandle_t handle, cudaStream_t stream) {
    return reduce(
        args, stream, handle,
        [](cublasHandle_t h, int n, const float* x, int inc, float* result) {
            return cublasSasum(h, n, x, inc, result);
        },
        "cublasSasum");
}

std::vector<Tensor> cuda_nrm2(const OpArgs& args, cublasHandle_t handle, cudaStream_t stream) {
    return reduce(
        args, stream, handle,
        [](cublasHandle_t h, int n, const float* x, int inc, float* result) {
            return cublasSnrm2(h, n, x, inc, result);
        },
        "cublasSnrm2");
}

// out = alpha x: x packed into the contiguous output on the device, then scaled in place.
std::vector<Tensor> cuda_scal(const OpArgs& args, cublasHandle_t handle, cudaStream_t stream) {
    try {
        const Tensor& x = args.inputs[0];
        const Tensor& out = args.outputs[0];
        const int n = to_int(x.size(0), "a vector length");
        float* dst = TensorAccess::data<float>(out);
        cuda::pack_vector(dst, TensorAccess::data<float>(x), n, x.strides()[0], stream);
        HostScalars scalars(handle);
        check(cublasSscal(handle, n, &args.alpha, dst, 1), "cublasSscal");
    } catch (...) {
        cudaStreamSynchronize(stream);
        throw;
    }
    return {};
}

// A contiguous view is one copy. Otherwise the innermost two merged dimensions are one
// pack_block, once per index of the outer ones (a transposed or sliced matrix is a single block).
std::vector<Tensor> cuda_copy(const OpArgs& args, cublasHandle_t, cudaStream_t stream) {
    try {
        const Tensor& x = args.inputs[0];
        const Tensor& out = args.outputs[0];
        if (out.nbytes() != static_cast<std::size_t>(out.numel()) * sizeof(float)) {
            throw std::invalid_argument("CUDA copy: only 4-byte elements are supported");
        }
        const float* src = TensorAccess::data<float>(x);
        float* dst = TensorAccess::data<float>(out);
        const Dims dims = merged_dims(x);
        const std::size_t count = dims.sizes.size();
        if (count == 1) {
            cuda::pack_vector(dst, src, dims.sizes[0], dims.strides[0], stream);
            return {};
        }
        const std::int64_t rows = dims.sizes[count - 2], cols = dims.sizes[count - 1];
        const std::size_t outer = count - 2;
        std::vector<std::int64_t> index(outer, 0);
        for (std::int64_t done = 0; done < out.numel(); done += rows * cols) {
            std::int64_t at = 0;
            for (std::size_t d = 0; d < outer; ++d) {
                at += index[d] * dims.strides[d];
            }
            cuda::pack_block(dst + done, src + at, rows, cols, dims.strides[count - 2],
                             dims.strides[count - 1], stream);
            for (std::size_t d = outer; d-- > 0;) { // next index, innermost of the outer dims first
                if (++index[d] < dims.sizes[d]) {
                    break;
                }
                index[d] = 0;
            }
        }
    } catch (...) {
        cudaStreamSynchronize(stream);
        throw;
    }
    return {};
}

} // namespace mensurflow::detail
