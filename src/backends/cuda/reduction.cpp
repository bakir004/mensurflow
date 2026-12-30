#include "backends/cuda/reduction.hpp"
#include "backends/cuda/jit.hpp"
#include "backends/cuda/strided_dims.hpp"
#include "core/tensor_access.hpp"

#include <algorithm>
#include <limits>

namespace mensurflow::detail {

namespace {
// Both passes use the same accumulator type and final argument (divisor or identity).
template <typename Accumulator, typename Param>
std::vector<Tensor> reduce(const OpArgs& args, cudaStream_t stream, const char* first_kernel,
                           const char* last_kernel, Param param) {
    const Tensor& x = args.inputs[0];
    long long n = x.numel();
    const float* src = n ? TensorAccess::data<float>(x) : nullptr;
    float* dst = TensorAccess::data<float>(args.outputs[0]);
    StridedDims dims{};
    if (n && !x.is_contiguous()) {
        dims = cuda::strided_dims(merged_dims(x));
    }

    // One block even for sum(empty), which writes zero without reading the input.
    // Limit workspace to at most 8 KiB. Larger inputs use the kernel's grid-stride loop.
    int blocks = static_cast<int>(std::min(1024LL, 1 + (n - 1) / MF_BLOCK_THREADS));
    std::vector<Tensor> keep;
    Accumulator* partials = nullptr;
    if (blocks > 1) {
        keep.push_back(
            Tensor::empty({blocks * static_cast<int>(sizeof(Accumulator))}, DType::U8, x.device()));
        partials = TensorAccess::data<Accumulator>(keep.front());
    }
    void* first[] = {&src, &n, &dims, &partials, &dst, &param};
    cuda::launch_blocks(first_kernel, blocks, first, stream);
    if (partials) {
        void* last[] = {&partials, &blocks, &dst, &param};
        try {
            cuda::launch_blocks(last_kernel, 1, last, stream);
        } catch (...) {
            cudaStreamSynchronize(stream); // first pass still owns the workspace
            throw;
        }
    }
    return keep;
}

std::vector<Tensor> reduce_axis(const OpArgs& args, cudaStream_t stream, bool average) {
    const Tensor& x = args.inputs[0];
    const Tensor& out = args.outputs[0];
    long long lines = out.numel();
    if (lines == 0) {
        return {};
    }
    long long width = x.size(args.axis);
    long long stride = x.strides()[args.axis];
    long long divisor = average ? width : 1;
    const float* src = width ? TensorAccess::data<float>(x) : nullptr;
    float* dst = TensorAccess::data<float>(out);
    // Dropping the axis and keeping it at size one have the same linear output order.
    StridedDims dims = cuda::strided_dims(merged_dims(x, args.axis));
    void* params[] = {&src, &dst, &dims, &lines, &width, &stride, &divisor};
    const int blocks = static_cast<int>(std::min(65535LL, lines));
    cuda::launch_blocks("reduce_axis_f32", blocks, params, stream);
    return {};
}
} // namespace

std::vector<Tensor> cuda_sum(const OpArgs& args, cublasHandle_t, cudaStream_t stream) {
    return reduce<double>(args, stream, "reduce_f32", "finish_reduce_f32", 1LL);
}

std::vector<Tensor> cuda_mean(const OpArgs& args, cublasHandle_t, cudaStream_t stream) {
    return reduce<double>(args, stream, "reduce_f32", "finish_reduce_f32",
                          static_cast<long long>(args.inputs[0].numel()));
}

std::vector<Tensor> cuda_max(const OpArgs& args, cublasHandle_t, cudaStream_t stream) {
    return reduce<float>(args, stream, "extrema_f32", "finish_extrema_f32",
                         -std::numeric_limits<float>::infinity());
}

std::vector<Tensor> cuda_min(const OpArgs& args, cublasHandle_t, cudaStream_t stream) {
    return reduce<float>(args, stream, "extrema_f32", "finish_extrema_f32",
                         std::numeric_limits<float>::infinity());
}

std::vector<Tensor> cuda_axis_sum(const OpArgs& args, cublasHandle_t, cudaStream_t stream) {
    return reduce_axis(args, stream, false);
}

std::vector<Tensor> cuda_axis_mean(const OpArgs& args, cublasHandle_t, cudaStream_t stream) {
    return reduce_axis(args, stream, true);
}

} // namespace mensurflow::detail
