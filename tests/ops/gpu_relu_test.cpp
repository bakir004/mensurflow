// relu through the public API on every device that has a kernel for it (CPU, CUDA), bit for bit
// against a reference that works on the bit patterns (reference/relu_cases.hpp). So the devices
// also agree with each other on NaN payloads, signed zeros, infinities and denormals.
// Covered: lengths around the CUDA kernel's block size and a large one; every kind of view, read on
// the GPU without a host copy; empty tensors; rejected arguments; inputs released before the
// result is read; and relu(matmul(a, b)) staying on the GPU until the result is read.
//
//   gpu_relu_test [--require-cuda]
//
// --require-cuda turns a missing CUDA device into a failure, so a strict run cannot pass by
// testing only the CPU.
#include "core/dispatcher.hpp" // detail::NotImplemented
#include "mensurflow/mensurflow.hpp"
#include "reference/relu_cases.hpp"
#include "test_util.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mensurflow;

namespace {

void require_bits(const std::vector<float>& actual, const std::vector<std::uint32_t>& expected,
                  const std::string& what) {
    const auto got = reference::to_bits(actual);
    test::require(got.size() == expected.size(), what + ": size");
    for (std::size_t i = 0; i < got.size(); ++i) {
        test::require(got[i] == expected[i], what + ": element " + std::to_string(i) + " is " +
                                                 std::to_string(actual[i]) + ", expected " +
                                                 std::to_string(reference::from_bits(expected[i])));
    }
}

// On CUDA, runs `ops` and requires exactly `dispatches` kernels and no host copy or host wait. The
// CPU has no such counters.
template <typename Ops>
auto resident(Device d, std::uint64_t dispatches, const std::string& what, Ops&& ops) {
    const StreamStats before = stream_stats(d);
    auto result = ops();
    const StreamStats after = stream_stats(d);
    if (d.type == DeviceType::CUDA) {
        test::require(after.dispatches - before.dispatches == dispatches,
                      what + ": every op ran as a CUDA kernel");
        test::require(after.transfers == before.transfers && after.waits == before.waits,
                      what + ": no host copy or wait");
    }
    return result;
}

void test_views(Device d) {
    const Execution on = test::execution_on(d);
    for (const auto& view : reference::relu_views()) {
        const std::string what = "relu " + view.name + " on " + to_string(d);
        const auto host = reference::relu_input(view.elements);
        const Tensor x = view.make(Tensor::from_vector(host, {view.elements}, d));
        const Tensor y = resident(d, 1, what, [&] { return relu(x, on); });
        test::require(y.device() == d && y.shape() == x.shape() && y.is_contiguous(),
                      what + ": device, shape and layout");
        // The input as the host sees it, made without the device under test.
        const Tensor on_host = view.make(Tensor::from_vector(host, {view.elements}));
        const auto input = on_host.to_vector<float>();
        require_bits(y.to_vector<float>(), reference::relu_bits(input), what);
        require_bits(x.to_vector<float>(), reference::to_bits(input), what + ": input unchanged");
    }
}

void test_edges(Device d) {
    const Execution on = test::execution_on(d);
    const std::string where = " on " + to_string(d);
    const auto special = reference::relu_special_values();
    const auto count = static_cast<std::int64_t>(special.size());
    require_bits(relu(Tensor::from_vector(special, {count}, d), on).to_vector<float>(),
                 reference::relu_bits(special), "relu of special values" + where);

    const std::int64_t large = 3000001;
    const auto host = reference::relu_input(large);
    require_bits(relu(Tensor::from_vector(host, {large}, d), on).to_vector<float>(),
                 reference::relu_bits(host), "relu of 3,000,001 elements" + where);

    for (const Shape& shape : {Shape{0}, Shape{3, 0, 5}}) {
        const Tensor empty = relu(Tensor::empty(shape, DType::F32, d), on);
        test::require(empty.shape() == shape && empty.device() == d,
                      "relu of an empty tensor" + where);
    }
    test::require(relu(Tensor::empty({4, 0}, DType::F32, d).transpose(0, 1), on).shape() ==
                      Shape({0, 4}),
                  "relu of an empty view" + where);

    test::require_throws<std::invalid_argument>([&] { relu(Tensor{}, on); }, "undefined" + where);
    for (const std::int64_t n : {0, 4}) {
        test::require_throws<detail::NotImplemented>(
            [&] { relu(Tensor::empty({n}, DType::I32, d), on); }, "relu i32" + where);
    }
}

// The op returns before a GPU finishes. An input dropped right after the call, with its memory
// handed to new tensors that are overwritten at once, must not change the result.
void test_lifetimes(Device d) {
    const Execution on = test::execution_on(d);
    const std::int64_t rows = 1200, cols = 1500;
    const auto host = reference::relu_input(rows * cols);
    for (const bool transposed : {false, true}) {
        Tensor y;
        {
            const Tensor x = Tensor::from_vector(host, {rows, cols}, d);
            y = relu(transposed ? x.transpose(0, 1) : x, on);
        }
        std::vector<Tensor> reuse;
        for (int i = 0; i < 3; ++i) {
            reuse.push_back(Tensor::full({rows, cols}, 1e9f, DType::F32, d));
        }
        const Tensor x = Tensor::from_vector(host, {rows, cols});
        require_bits(y.to_vector<float>(),
                     reference::relu_bits((transposed ? x.transpose(0, 1) : x).to_vector<float>()),
                     "relu after its input was released on " + to_string(d));
    }
}

// relu(matmul(a, b)), and the same on views of the product, checked bit for bit against the CPU.
// The factors are small integers, so every product is exact and both devices agree on all bits.
void test_chain(Device d) {
    const Execution on = test::execution_on(d);
    const std::int64_t m = 65, k = 33, n = 130;
    std::vector<float> a(static_cast<std::size_t>(m * k)), b(static_cast<std::size_t>(k * n));
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<float>(static_cast<int>(i * 7 % 11) - 5);
    }
    for (std::size_t i = 0; i < b.size(); ++i) {
        b[i] = static_cast<float>(static_cast<int>(i * 5 % 13) - 6);
    }
    std::vector<float> product(static_cast<std::size_t>(m * n));
    for (std::int64_t i = 0; i < m; ++i) {
        for (std::int64_t j = 0; j < n; ++j) {
            float sum = 0;
            for (std::int64_t p = 0; p < k; ++p) {
                sum +=
                    a[static_cast<std::size_t>(i * k + p)] * b[static_cast<std::size_t>(p * n + j)];
            }
            product[static_cast<std::size_t>(i * n + j)] = sum;
        }
    }
    const Tensor left = Tensor::from_vector(a, {m, k}, d),
                 right = Tensor::from_vector(b, {k, n}, d);
    const std::string what = "relu(matmul(a, b)) on " + to_string(d);
    const StreamStats before = stream_stats(d);
    const Tensor y = resident(d, 2, what, [&] { return relu(matmul(left, right, on), on); });
    const Tensor z = resident(d, 2, what + ", transposed product",
                              [&] { return relu(matmul(left, right, on).transpose(0, 1), on); });
    const StreamStats chain = stream_stats(d);
    test::require(y.device() == d && z.device() == d, what + ": device");
    require_bits(y.to_vector<float>(), reference::relu_bits(product), what);
    const StreamStats read = stream_stats(d);
    const auto want = Tensor::from_vector(product, {m, n}).transpose(0, 1).to_vector<float>();
    require_bits(z.to_vector<float>(), reference::relu_bits(want), what + ", transposed product");
    if (d.type == DeviceType::CUDA) {
        std::cout << "  relu(matmul(a, b)), twice: " << chain.dispatches - before.dispatches
                  << " kernels, " << chain.waits - before.waits << " waits, "
                  << chain.transfers - before.transfers
                  << " transfers; reading one result: " << read.waits - chain.waits << " waits, "
                  << read.transfers - chain.transfers << " transfers\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    return test::run("gpu_relu_test", [&] {
        bool require_cuda = false;
        for (int i = 1; i < argc; ++i) {
            const std::string option = argv[i];
            if (option != "--require-cuda") {
                throw std::invalid_argument("unknown option: " + option);
            }
            require_cuda = true;
        }
        bool cuda = false;
        for (const Device d : list_devices()) {
            if (d.type != DeviceType::CPU && d.type != DeviceType::CUDA) {
                // No relu kernel there yet: an error, never a silent run somewhere else.
                test::require_throws<detail::NotImplemented>(
                    [&] { relu(Tensor::empty({4}, DType::F32, d), Execution::GPU); },
                    "relu on " + to_string(d));
                continue;
            }
            std::cout << "relu on " << to_string(d) << '\n';
            test_views(d);
            test_edges(d);
            test_lifetimes(d);
            test_chain(d);
            cuda = cuda || d.type == DeviceType::CUDA;
        }
        test::require(cuda || !require_cuda, "--require-cuda: no CUDA device");
    });
}
