// Runs the source of the CUDA kernels (src/backends/cuda/kernels/*.cu) on the CPU: the
// CUDA keywords are defined away, and a loop plays the grid, one thread at a time. That checks the
// kernels' indexing and arithmetic on machines without an NVIDIA GPU, CI included. It says nothing
// about the launch, the stream or real hardware: run gpu_relu_test and gpu_reduction_test with --require-cuda for those.
#include "backends/cuda/strided_dims.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/extrema_cases.hpp"
#include "reference/relu_cases.hpp"
#include "test_util.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

struct Index {
    unsigned int x = 0;
};

static Index blockIdx, threadIdx;

#ifdef _MSC_VER
// MSVC 19.50 at /O2 compiles `v <= 0 ? 0 : v` to maxss, which returns -0 for -0: it would hide that
// bug if a kernel had it.
#pragma optimize("", off)
#endif
#define __global__
#define __device__
#include "backends/cuda/kernels/elementwise.cu"

// The reduction reads only higher-numbered lanes at each shuffle. Execute threads in
// descending order so those lanes have already supplied their values, and so warp zero
// sees the other warps' partials. This models arithmetic only, not barrier correctness.
static Index gridDim;
static unsigned shuffle_step;
static double lanes[10][32]; // five shuffles per warp reduction, up to two reductions per thread

static double __shfl_down_sync(unsigned, double value, int offset) {
    const unsigned lane = threadIdx.x % 32;
    auto& stage = lanes[shuffle_step++];
    stage[lane] = value;
    return lane + offset < 32 ? stage[lane + offset] : value;
}

using std::signbit;
#define __shared__ static
#define __syncthreads() ((void)0)
#include "backends/cuda/kernels/reduction.cu"
#undef __syncthreads
#undef __shared__
#undef __global__
#undef __device__

using namespace mensurflow;

namespace {

template <typename Kernel> void run_grid(std::int64_t n, Kernel&& kernel) {
    const std::int64_t blocks = (n + MF_BLOCK_THREADS - 1) / MF_BLOCK_THREADS;
    for (std::int64_t block = 0; block < blocks; ++block) {
        blockIdx.x = static_cast<unsigned int>(block);
        for (threadIdx.x = 0; threadIdx.x < MF_BLOCK_THREADS; ++threadIdx.x) {
            kernel();
        }
    }
}

template <typename Kernel> void run_reduction(unsigned blocks, Kernel kernel) {
    gridDim.x = blocks;
    for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x) {
        for (int t = MF_BLOCK_THREADS - 1; t >= 0; --t) {
            threadIdx.x = static_cast<unsigned>(t);
            shuffle_step = 0;
            kernel();
        }
    }
}

void test_reduction() {
    for (int n : {0, 1, 255, 256, 257, 1000003}) {
        for (int stride : {0, 1, 2}) {
            std::vector<float> x(2 * n);
            for (int i = 0; i < 2 * n; ++i)
                x[i] = static_cast<float>(i % 19 - 8);
            double total = 0;
            for (int i = 0; i < n; ++i)
                total += x[i * stride];
            StridedDims dims{};
            if (stride != 1) {
                dims.rank = 1;
                dims.size[0] = n;
                dims.stride[0] = stride;
            }
            for (int divisor : {1, n}) {
                if (!divisor)
                    continue;
                float result = -1;
                const int blocks = n <= MF_BLOCK_THREADS ? 1 : 513;
                std::vector<double> partials(blocks);
                run_reduction(blocks, [&] {
                    reduce_f32(x.data(), n, dims, blocks > 1 ? partials.data() : nullptr, &result,
                               divisor);
                });
                if (blocks > 1) {
                    run_reduction(
                        1, [&] { finish_reduce_f32(partials.data(), blocks, &result, divisor); });
                }
                test::require(result == static_cast<float>(total / divisor),
                              "CUDA reduction arithmetic");
            }
        }
    }
}

void test_extrema() {
    auto check = [](const float* src, long long n, StridedDims dims, float hi, float lo,
                    const std::string& name) {
        const int blocks = static_cast<int>(std::min(1024LL, 1 + (n - 1) / MF_BLOCK_THREADS));
        for (bool maximum : {true, false}) {
            const float inf = std::numeric_limits<float>::infinity();
            const float identity = maximum ? -inf : inf;
            float result = 1234.0f;
            std::vector<float> partials(blocks);
            run_reduction(blocks, [&] {
                extrema_f32(src, n, dims, blocks > 1 ? partials.data() : nullptr, &result,
                            identity);
            });
            if (blocks > 1) {
                run_reduction(
                    1, [&] { finish_extrema_f32(partials.data(), blocks, &result, identity); });
            }
            test::require(reference::same_extremum(result, maximum ? hi : lo),
                          name + (maximum ? " max" : " min"));
        }
    };
    for (const auto& c : reference::extrema_cases()) {
        check(c.input.data(), c.input.size(), {}, c.maximum, c.minimum, c.name);
    }
    const std::vector<float> data{99, 7, -100, -4, 100, 3};
    const auto view =
        Tensor::from_vector(data, {1, 6}).slice(1, 1, 6, 2).expand({257, 3}).transpose(0, 1);
    check(data.data() + view.offset(), view.numel(),
          detail::cuda::strided_dims(detail::merged_dims(view)), 7, -4,
          "stepped broadcast transpose");
}

void test_axis_reduction() {
    std::vector<float> data(3 * 517 * 5);
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>(static_cast<int>(i % 43) - 12);
    }
    auto check = [&](const Tensor& x, int axis) {
        const auto dims = detail::cuda::strided_dims(detail::merged_dims(x, axis));
        const auto width = x.size(axis);
        const float* src = width ? data.data() + x.offset() : nullptr;
        for (bool average : {false, true}) {
            if (average && !width)
                continue;
            const auto want = (average ? mean(x, axis) : sum(x, axis)).to_vector<float>();
            std::vector<float> got(want.size(), -999.0f);
            run_reduction(static_cast<unsigned>(want.size()), [&] {
                reduce_axis_f32(src, got.data(), dims, want.size(), width, x.strides()[axis],
                                average ? width : 1);
            });
            test::require(got == want, "CUDA axis reduction " + to_string(x.shape()) + " axis " +
                                           std::to_string(axis));
        }
    };
    const auto x = Tensor::from_vector(data, {3, 517, 5});
    for (int axis : {0, 1, 2}) {
        check(x, axis);
        check(x.transpose(0, 2).slice(1, 1, 517, 2), axis);
        check(x.slice(0, 0, 1).expand({4, 517, 5}), axis);
    }
    check(x.view({x.numel()}), 0);
    check(Tensor::empty({3, 0, 2}, DType::F32), 1);
}

void test_views() {
    constexpr float guard = 12345.0f;
    for (const auto& view : reference::relu_views()) {
        const auto host = reference::relu_input(view.elements);
        const Tensor x = view.make(Tensor::from_vector(host, {view.elements}));
        const auto copied = reference::to_bits(x.to_vector<float>());
        const auto expected = reference::relu_bits(x.to_vector<float>());
        const std::int64_t n = x.numel();
        const float* first = host.data() + x.offset();
        const StridedDims dims = detail::cuda::strided_dims(detail::merged_dims(x));
        // Room after the output, to catch a thread past the end that writes anyway.
        std::vector<float> out(static_cast<std::size_t>(n) + MF_BLOCK_THREADS, guard);
        const auto check = [&](const std::string& kernel, const std::vector<std::uint32_t>& all) {
            const auto got = reference::to_bits(out);
            for (std::size_t i = 0; i < got.size(); ++i) {
                const std::uint32_t want = i < all.size() ? all[i] : reference::to_bits({guard})[0];
                test::require(got[i] == want,
                              kernel + ", " + view.name + ": element " + std::to_string(i));
            }
        };
        run_grid(n, [&] { relu_strided(first, out.data(), n, dims); });
        check("relu_strided", expected);
        const std::vector<std::uint32_t> in = reference::to_bits(host);
        std::vector<std::uint32_t> copy(out.size(), reference::to_bits({guard})[0]);
        run_grid(n, [&] { copy_strided(in.data() + x.offset(), copy.data(), n, dims); });
        std::memcpy(out.data(), copy.data(), copy.size() * sizeof(float));
        check("copy_strided", copied);
        if (x.is_contiguous()) {
            test::require(dims.rank == 1 && (dims.stride[0] == 1 || n == 1),
                          view.name + ": a contiguous view merges into one dimension");
            out.assign(out.size(), guard);
            run_grid(n, [&] { relu_contiguous(first, out.data(), n); });
            check("relu_contiguous", expected);
        }
    }
}

// Offsets of indices around and beyond 2^32, against the coordinates taken with % and /. No memory
// is read, so the views can be larger than any machine's.
void test_offsets() {
    const std::vector<std::vector<long long>> shapes = {
        {8, 1LL << 30},    {3, 5, (1LL << 32) + 7},   {(1LL << 33) + 1, 3},
        {65537, 65537, 5}, {1LL << 20, 7, 1LL << 13}, {(1LL << 34) + 3}};
    for (const auto& shape : shapes) {
        StridedDims dims{};
        dims.rank = static_cast<int>(shape.size());
        long long count = 1;
        for (int d = 0; d < dims.rank; ++d) {
            dims.size[d] = shape[static_cast<std::size_t>(d)];
            dims.stride[d] = 1000003LL * (d + 1) - (d == 1 ? 1000003LL * 2 : 0); // axis 1: 0
            count *= dims.size[d];
        }
        std::vector<long long> indices = {0, 1, count / 3, count / 2 + 1, count - 1};
        for (const long long around : {1LL << 31, 1LL << 32, 1LL << 33}) {
            for (long long i = around - 2; i <= around + 2; ++i) {
                indices.push_back(i);
            }
        }
        for (const long long index : indices) {
            if (index >= count) {
                continue;
            }
            long long rest = index, want = 0;
            for (int d = dims.rank - 1; d >= 0; --d) {
                want += rest % dims.size[d] * dims.stride[d];
                rest /= dims.size[d];
            }
            test::require(strided_offset(dims, index) == want,
                          "strided_offset of index " + std::to_string(index));
        }
    }
}

} // namespace

int main() {
    return test::run("cuda_kernel_source_test", [] {
        test_views();
        test_offsets();
        test_reduction();
        test_axis_reduction();
        test_extrema();
    });
}
