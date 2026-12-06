// Tests the Vulkan backend on every Vulkan device (skipped when there is none):
//   - transfers: round trips of empty, small and odd sizes, strided views, copy_from into a view
//   - matmul against a float64 reference on shapes below, at and above the tile sizes, on views
//     that start partway into their buffer, transposed views, and with several tile configurations
//     (the auto-tuner's settings reach the shader as specialization constants)
//   - long chains of dispatches (several command-buffer batches) whose intermediate tensors are
//     freed while the GPU still uses them: the results stay right and the memory is recycled
//   - invalid tile configurations are rejected
//   - with MENSURFLOW_VULKAN_VALIDATION=1 (CTest sets it), the validation layer reports no error
#include "backends/vulkan/core/device.hpp"
#include "core/dispatcher.hpp"
#include "core/registry.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/blas.hpp"
#include "test_util.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace mensurflow;

namespace {

// Multiples of 0.25 in [-4, 4]: products and partial sums are exact in float32.
std::vector<float> make_input(std::int64_t n, std::uint32_t seed) {
    std::vector<float> v(static_cast<std::size_t>(n));
    std::uint32_t state = seed;
    for (auto& x : v) {
        state = state * 1664525u + 1013904223u;
        x = static_cast<float>(static_cast<int>(state >> 12) % 33 - 16) / 4;
    }
    return v;
}

struct Shape3 {
    std::int64_t m, n, k;
};

std::string name(const Shape3& s) {
    return std::to_string(s.m) + "x" + std::to_string(s.n) + "x" + std::to_string(s.k);
}

const Shape3 shapes[] = {{1, 1, 1},      {1, 33, 7},     {33, 1, 9},      {7, 9, 5},
                         {16, 16, 16},   {63, 65, 31},   {64, 64, 64},    {65, 130, 17},
                         {129, 63, 200}, {200, 300, 50}, {256, 256, 256}, {3, 1000, 2},
                         {1000, 3, 40}};

void check(const std::vector<float>& got, const std::vector<float>& a, const std::vector<float>& b,
           const Shape3& s, const std::string& what) {
    const auto want = reference::matmul(a.data(), b.data(), s.m, s.n, s.k);
    test::require(got.size() == want.value.size(), what + ": wrong size");
    for (std::size_t i = 0; i < got.size(); ++i) {
        test::require(std::abs(static_cast<double>(got[i]) - want.value[i]) <=
                          reference::matmul_tolerance(want.magnitude[i]),
                      what + ": entry " + std::to_string(i) + " got " + std::to_string(got[i]) +
                          ", want " + std::to_string(want.value[i]));
    }
}

vk::Device& vulkan_device(Device device) {
    auto& backend = detail::Registry::instance().get(device);
    auto& stream = static_cast<vk::Stream&>(backend.stream(device.index));
    return stream.device();
}

void test_transfers(Device device) {
    for (std::int64_t n : {0, 1, 3, 1000, 65537}) {
        const auto host = make_input(n, 11);
        const Tensor t = Tensor::from_vector(host, {n}, device);
        test::require(t.device() == device, "tensor is on the vulkan device");
        test::require(t.to_vector<float>() == host, "round trip of " + std::to_string(n));
    }
    // A strided view is gathered on the host side.
    const auto host = make_input(6 * 5, 12);
    const Tensor m = Tensor::from_vector(host, {6, 5}, device);
    const auto column = m.select(1, 2).to_vector<float>();
    for (int i = 0; i < 6; ++i) {
        test::require(column[static_cast<std::size_t>(i)] ==
                          host[static_cast<std::size_t>(i * 5 + 2)],
                      "strided column read");
    }
    // copy_from writes into the middle of a buffer.
    Tensor target = Tensor::zeros({4, 5}, DType::F32, device);
    Tensor rows = target.slice(0, 1, 3);
    rows.copy_from(Tensor::from_vector(make_input(10, 13), {2, 5}, device));
    const auto got = target.to_vector<float>();
    const auto src = make_input(10, 13);
    for (int i = 0; i < 20; ++i) {
        const float want = (i >= 5 && i < 15) ? src[static_cast<std::size_t>(i - 5)] : 0.0f;
        test::require(got[static_cast<std::size_t>(i)] == want, "copy_from into a row slice");
    }
    // Moving between devices.
    const Tensor back = m.to(Device{DeviceType::CPU, 0});
    test::require(back.to_vector<float>() == host, "vulkan -> cpu");
}

void test_matmul(Device device) {
    for (const Shape3& s : shapes) {
        const auto a = make_input(s.m * s.k, 1);
        const auto b = make_input(s.k * s.n, 2);
        const Tensor c = matmul(Tensor::from_vector(a, {s.m, s.k}, device),
                                Tensor::from_vector(b, {s.k, s.n}, device), Execution::GPU);
        test::require(c.device() == device, "result stays on the device");
        check(c.to_vector<float>(), a, b, s, "matmul " + name(s));
    }
    // Inputs that start partway into their buffer.
    const Shape3 s{45, 70, 33};
    const auto a = make_input((s.m + 3) * s.k, 7);
    const auto b = make_input((s.k + 5) * s.n, 8);
    const Tensor va = Tensor::from_vector(a, {s.m + 3, s.k}, device).slice(0, 3, 3 + s.m);
    const Tensor vb = Tensor::from_vector(b, {s.k + 5, s.n}, device).slice(0, 5, 5 + s.k);
    test::require(va.offset() > 0 && va.is_contiguous(), "a contiguous view with an offset");
    check(matmul(va, vb, Execution::GPU).to_vector<float>(),
          std::vector<float>(a.begin() + 3 * s.k, a.end()),
          std::vector<float>(b.begin() + 5 * s.n, b.end()), s, "offset views");

    // A transposed input is made contiguous by the op before it reaches the kernel.
    const auto at = make_input(20 * 30, 9); // A^T stored as 20 x 30, so A is 30 x 20
    const auto bt = make_input(20 * 10, 10);
    const Tensor ta = Tensor::from_vector(at, {20, 30}, device).transpose(0, 1);
    std::vector<float> a_rows(30 * 20);
    for (int i = 0; i < 30; ++i) {
        for (int j = 0; j < 20; ++j) {
            a_rows[static_cast<std::size_t>(i * 20 + j)] = at[static_cast<std::size_t>(j * 30 + i)];
        }
    }
    check(matmul(ta, Tensor::from_vector(bt, {20, 10}, device), Execution::GPU).to_vector<float>(),
          a_rows, bt, {30, 10, 20}, "transposed input");

    // k == 0 gives zeros; m == 0 an empty result.
    const Tensor zero_k = matmul(Tensor::empty({3, 0}, DType::F32, device),
                                 Tensor::empty({0, 4}, DType::F32, device), Execution::GPU);
    test::require(zero_k.to_vector<float>() == std::vector<float>(12, 0.0f), "k == 0");
    test::require(matmul(Tensor::empty({0, 5}, DType::F32, device),
                         Tensor::from_vector(make_input(10, 3), {5, 2}, device), Execution::GPU)
                          .numel() == 0,
                  "m == 0");
}

// The kernel with explicit tile settings, as the auto-tuner calls it.
void test_configs(Device device) {
    auto& registry = detail::Registry::instance();
    const detail::KernelKey key{detail::OpId::Matmul, DeviceType::Vulkan, DType::F32};
    const detail::KernelFn kernel = registry.dispatcher().lookup(key);
    test::require(registry.dispatcher().tunable(key) != nullptr, "the Vulkan matmul is tunable");
    detail::Stream& stream = registry.get(device).stream(device.index);

    const std::int64_t configs[][5] = {
        {64, 64, 16, 4, 4},  {32, 32, 8, 2, 2},   {16, 16, 32, 1, 1}, {128, 64, 8, 8, 4},
        {64, 128, 16, 4, 8}, {128, 128, 8, 8, 8}, {32, 64, 32, 4, 2}, {16, 128, 16, 1, 8},
    };
    for (const auto& c : configs) {
        detail::OpArgs args;
        args.tuning.values = {c[0], c[1], c[2], c[3], c[4], 0, 0, 0};
        args.tuning.size = 5;
        const std::string label = "tile " + std::to_string(c[0]) + "x" + std::to_string(c[1]) +
                                  "x" + std::to_string(c[2]) + " micro " + std::to_string(c[3]) +
                                  "x" + std::to_string(c[4]);
        for (const Shape3& s : {Shape3{63, 65, 31}, Shape3{129, 200, 77}, Shape3{1, 300, 5}}) {
            const auto a = make_input(s.m * s.k, 21);
            const auto b = make_input(s.k * s.n, 22);
            args.inputs = {Tensor::from_vector(a, {s.m, s.k}, device),
                           Tensor::from_vector(b, {s.k, s.n}, device)};
            args.outputs = {Tensor::empty({s.m, s.n}, DType::F32, device)};
            kernel(args, stream);
            check(args.outputs[0].to_vector<float>(), a, b, s, label + " " + name(s));
        }
    }

    detail::OpArgs bad;
    bad.inputs = {Tensor::zeros({4, 4}, DType::F32, device),
                  Tensor::zeros({4, 4}, DType::F32, device)};
    bad.outputs = {Tensor::empty({4, 4}, DType::F32, device)};
    bad.tuning.size = 5;
    bad.tuning.values = {64, 64, 16, 3, 4, 0, 0, 0}; // 64 is not a multiple of 3
    test::require_throws<std::invalid_argument>([&] { kernel(bad, stream); }, "bm % tm != 0");
    bad.tuning.values = {128, 128, 16, 1, 1, 0, 0, 0}; // 16384 threads
    test::require_throws<std::invalid_argument>([&] { kernel(bad, stream); }, "too many threads");
}

// x <- x W, 600 times, with every intermediate freed as soon as the next one is queued. That is
// more dispatches than one batch holds, and buffers freed while the GPU still reads them.
void test_long_chain(Device device) {
    vk::Device& vulkan = vulkan_device(device);
    const auto before = vulkan.memory().stats();
    const auto dispatches_before = vulkan.stream().stats().dispatches;

    const std::int64_t n = 24;
    std::vector<float> w(static_cast<std::size_t>(n * n), 0.0f);
    for (std::int64_t i = 0; i < n; ++i) {
        w[static_cast<std::size_t>(i * n + (i + 1) % n)] = 1.0f; // a cyclic shift: exact
    }
    const Tensor weight = Tensor::from_vector(w, {n, n}, device);
    auto x0 = make_input(4 * n, 31);
    Tensor x = Tensor::from_vector(x0, {4, n}, device);
    const int steps = 600;
    for (int step = 0; step < steps; ++step) {
        x = matmul(x, weight, Execution::GPU);
    }
    // Shifting by 600 columns is shifting by 600 mod 24 = 0.
    test::require(x.to_vector<float>() == x0, "600 chained matmuls");
    const auto after_stream = vulkan.stream().stats();
    test::require(after_stream.dispatches - dispatches_before == steps, "one dispatch per matmul");
    test::require(after_stream.submits >= steps / 256, "the chain spans several batches");

    x = Tensor{};
    vulkan.stream().synchronize();
    const auto after = vulkan.memory().stats();
    // The 600 intermediates came from the pool; only a handful of real allocations were made.
    test::require(after.vk_allocations <= before.vk_allocations + 8,
                  "buffers are recycled (" +
                      std::to_string(after.vk_allocations - before.vk_allocations) +
                      " new allocations)");
    test::require(after.live_allocations <= before.live_allocations + 1, "intermediates released");
}

} // namespace

int main() {
    return test::run("vulkan_test", [] {
        int tested = 0;
        for (Device device : list_devices()) {
            if (device.type != DeviceType::Vulkan) {
                continue;
            }
            std::cout << to_string(device) << ": "
                      << detail::Registry::instance().get(device).info(device.index).name
                      << (vk::validation_enabled() ? " (validation on)" : "") << '\n';
            test_transfers(device);
            test_matmul(device);
            test_configs(device);
            test_long_chain(device);
            ++tested;
        }
        if (tested == 0) {
            std::cout << "no Vulkan device: skipped\n";
        }
        test::require(vk::validation_errors() == 0,
                      std::to_string(vk::validation_errors()) + " Vulkan validation errors");
    });
}
