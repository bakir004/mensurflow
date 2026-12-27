// Runs the source of the CUDA kernels (src/backends/cuda/kernels/elementwise.cu) on the CPU: the
// CUDA keywords are defined away, and a loop plays the grid, one thread at a time. That checks the
// kernels' indexing and arithmetic on machines without an NVIDIA GPU, CI included. It says nothing
// about the launch, the stream or real hardware: gpu_relu_test --require-cuda does.
#include "backends/cuda/strided_dims.hpp"
#include "mensurflow/mensurflow.hpp"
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
    });
}
