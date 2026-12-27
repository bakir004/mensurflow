// relu on CUDA. The input is read in place whatever its strides (offset, stepped, transposed,
// broadcast, overlapping): packing a view first would cost a second pass. A view that is one
// contiguous run takes the simpler kernel.
#include "backends/cuda/elementwise.hpp"
#include "backends/cuda/jit.hpp"
#include "backends/cuda/strided_dims.hpp"

#include "core/tensor_access.hpp"

namespace mensurflow::detail {

std::vector<Tensor> cuda_relu(const OpArgs& args, cublasHandle_t, cudaStream_t stream) {
    const Tensor& x = args.inputs[0];
    const Tensor& out = args.outputs[0];
    long long n = out.numel();
    if (n == 0) {
        return {};
    }
    const float* src = TensorAccess::data<float>(x);
    float* dst = TensorAccess::data<float>(out);
    const Dims merged = merged_dims(x);
    if (merged.sizes.size() == 1 && merged.strides[0] == 1) {
        void* kernel_args[] = {&src, &dst, &n};
        cuda::launch_elementwise("relu_contiguous", n, kernel_args, stream);
        return {};
    }
    StridedDims dims = cuda::strided_dims(merged);
    void* kernel_args[] = {&src, &dst, &n, &dims};
    cuda::launch_elementwise("relu_strided", n, kernel_args, stream);
    return {};
}

} // namespace mensurflow::detail
