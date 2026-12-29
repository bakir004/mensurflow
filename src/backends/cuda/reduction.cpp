#include "backends/cuda/reduction.hpp"
#include "backends/cuda/jit.hpp"
#include "backends/cuda/strided_dims.hpp"
#include "core/tensor_access.hpp"

#include <algorithm>

namespace mensurflow::detail {

namespace {
std::vector<Tensor> reduce(const OpArgs& args, cudaStream_t stream, bool average) {
    const Tensor& x = args.inputs[0];
    long long n = x.numel();
    long long divisor = average ? n : 1;
    const float* src = n ? TensorAccess::data<float>(x) : nullptr;
    float* dst = TensorAccess::data<float>(args.outputs[0]);
    StridedDims dims{};
    if (n && !x.is_contiguous()) {
        dims = cuda::strided_dims(merged_dims(x));
    }

    // One block even for sum(empty), which writes zero without reading the input.
    // Limit workspace to 8 KiB. Larger inputs use the kernel's grid-stride loop.
    int blocks = static_cast<int>(std::min(1024LL, 1 + (n - 1) / MF_BLOCK_THREADS));
    std::vector<Tensor> keep;
    double* partials = nullptr;
    if (blocks > 1) {
        keep.push_back(
            Tensor::empty({blocks * static_cast<int>(sizeof(double))}, DType::U8, x.device()));
        partials = TensorAccess::data<double>(keep.front());
    }
    void* first[] = {&src, &n, &dims, &partials, &dst, &divisor};
    cuda::launch_blocks("reduce_f32", blocks, first, stream);
    if (partials) {
        void* last[] = {&partials, &blocks, &dst, &divisor};
        try {
            cuda::launch_blocks("finish_reduce_f32", 1, last, stream);
        } catch (...) {
            cudaStreamSynchronize(stream); // first pass still owns the workspace
            throw;
        }
    }
    return keep;
}
} // namespace

std::vector<Tensor> cuda_sum(const OpArgs& args, cublasHandle_t, cudaStream_t stream) {
    return reduce(args, stream, false);
}

std::vector<Tensor> cuda_mean(const OpArgs& args, cublasHandle_t, cudaStream_t stream) {
    return reduce(args, stream, true);
}

} // namespace mensurflow::detail
