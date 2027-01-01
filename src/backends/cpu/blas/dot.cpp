// dot on the CPU: x·y, with one of our two OpenMP versions. Not the system BLAS: dot is bound by memory, and
// Accelerate's single-threaded sdot was 2.7–15× slower than this from 1 M elements up on an M3 Pro.
#include "backends/cpu/backend.hpp"
#include "tensor/tensor.hpp"

namespace mensurflow {

static float dot_scalar(const float* x, int64_t x_stride, const float* y, int64_t y_stride, int64_t n,
                        int threads) {
    float sum = 0;
#pragma omp parallel for num_threads(threads) reduction(+ : sum)
    for (int64_t i = 0; i < n; ++i) {
        sum += x[i * x_stride] * y[i * y_stride];
    }
    return sum;
}

static float dot_simd(const float* x, int64_t x_stride, const float* y, int64_t y_stride, int64_t n,
                      int threads) {
    float sum = 0;
#ifdef _MSC_VER // MSVC's OpenMP takes simd only on its own loop, not combined: it vectorizes this itself
#pragma omp parallel for num_threads(threads) reduction(+ : sum)
#else
#pragma omp parallel for simd num_threads(threads) reduction(+ : sum)
#endif
    for (int64_t i = 0; i < n; ++i) {
        sum += x[i * x_stride] * y[i * y_stride];
    }
    return sum;
}

Tensor cpu_dot(const Tensor& x, const Tensor& y, const DotKernel& how) {
    const int64_t n = x.shape[0];
    // dot reads 8 bytes per multiply-add, so it is bound by memory: a thread per 256 K elements (4096
    // elements on 1 thread, 1 M on 4) is about where more threads stop paying for themselves.
    const int threads = how.threads != 0 ? how.threads : cpu_default_threads(n, int64_t(1) << 18);
    const auto kernel = how.simd == Toggle::off ? dot_scalar : dot_simd;
    const float result = kernel(data<float>(x), x.strides[0], data<float>(y), y.strides[0], n, threads);
    return tensor({result}, {});
}

} // namespace mensurflow
