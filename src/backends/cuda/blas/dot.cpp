// dot on CUDA: through cuBLAS, which takes the strides of x and y as they are.
#include "backends/cuda/backend.hpp"
#include "backends/cuda/context.hpp"
#include "runtime/memory.hpp"
#include "runtime/stream.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>

namespace mensurflow {

Tensor cuda_dot(const Tensor& x, const Tensor& y, const DotKernel& how) {
    const int64_t n = x.shape[0];
    for (int64_t v : {n, x.strides[0], y.strides[0]}) {
        if (v > INT_MAX) {
            throw std::invalid_argument("mensurflow: dot: cuBLAS takes sizes and strides up to 2^31 - 1, not " +
                                        std::to_string(v));
        }
    }
    Tensor out = device_empty({}, how.device); // the sum, a 0-d tensor that stays on this GPU

    CudaContext& ctx = cuda_context(how.device.index);
    std::lock_guard<std::mutex> guard(ctx.lock);
    cuda_check(ctx, ctx.cuda->cudaSetDevice(ctx.index), "cudaSetDevice");
    float* dout = cuda_first(ctx, out);
    if (n == 0) {
        cuda_check(ctx, ctx.cuda->cudaMemset(dout, 0, sizeof(float)), "cudaMemset");
        return out;
    }
    // cublasSdot would write the sum to the host. As a gemv, x is a 1 × n matrix (column-major, its stride
    // as the leading dimension) times the vector y, and the 1-element result stays on the GPU.
    const float one = 1, zero = 0;
    cublas_check(ctx,
                 ctx.cuda->cublasSgemv(ctx.blas, cublas_op_n, 1, int(n), &one, cuda_first(ctx, x),
                                       int(std::max<int64_t>(1, x.strides[0])), cuda_first(ctx, y), int(y.strides[0]),
                                       &zero, dout, 1),
                 "cublasSgemv");
    count_work(how.device, 1, 1, 0);
    return out;
}

} // namespace mensurflow
