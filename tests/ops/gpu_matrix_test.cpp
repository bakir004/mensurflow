// Shared public-contract tests, with a scalar double reference independent of the kernels.
#include "mensurflow/mensurflow.hpp"
#include "test_util.hpp"
#include "../../observability/trace_collector.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#ifdef MF_MATRIX_VULKAN
#include "backends/vulkan/core/device.hpp"
#endif

using namespace mensurflow;
namespace {
Tensor values(Shape shape, Device d, int seed = 1) {
    std::vector<float> data(static_cast<std::size_t>(numel(shape)));
    for (std::size_t i = 0; i < data.size(); ++i)
        data[i] = float((i * 13 + seed * 7) % 23) * 0.125f - 1.0f;
    return Tensor::from_vector(data, shape, d);
}
void check(const Tensor& a, const Tensor& b, const Tensor* c, float alpha, float beta,
           bool ta = false, bool tb = false, bool plain = false, bool check_batch_dispatch = false) {
    const auto on = test::execution_on(a.device());
    const Tensor left = ta ? a.transpose(-2, -1) : a;
    const Tensor right = tb ? b.transpose(-2, -1) : b;
    const auto before = stream_stats(a.device());
    const Tensor actual = plain ? matmul(a, b, on) :
        gemm_strided_batched(a, b, alpha, c, beta, ta, tb, on);
    if (check_batch_dispatch && a.device().type == DeviceType::Vulkan) {
        const auto after = stream_stats(a.device());
        test::require(after.dispatches == before.dispatches + 1 &&
                          after.transfers == before.transfers && after.waits == before.waits &&
                          after.submits == before.submits,
                      "single Vulkan batch dispatch with resident inputs");
    }
    Shape ashape = actual.shape(), bshape = actual.shape();
    ashape.back() = left.size(-1);
    bshape[bshape.size() - 2] = right.size(-2);
    const auto av = left.expand(ashape).to_vector<float>();
    const auto bv = right.expand(bshape).to_vector<float>();
    const auto cv = c ? c->expand(actual.shape()).to_vector<float>() : std::vector<float>{};
    const auto got = actual.to_vector<float>();
    const auto m = left.size(-2), k = left.size(-1), n = right.size(-1);
    for (std::size_t q = 0; q < got.size(); ++q) {
        const auto row = (q / n) % m, col = q % n, batch = q / (m * n);
        double sum = 0;
        for (std::int64_t t = 0; t < k; ++t)
            sum += double(av[batch * m * k + row * k + t]) * bv[batch * k * n + t * n + col];
        const double expected = alpha * sum + (beta == 0 ? 0 : beta * cv[q]);
        test::require(std::abs(got[q] - expected) <= 1e-4 * std::max(1.0, std::abs(expected)),
                      "matrix scalar reference at " + std::to_string(q));
    }
    if (!plain && a.dim() == 2 && b.dim() == 2 && (!c || c->dim() == 2)) {
        const auto general = gemm(a, b, alpha, c, beta, ta, tb, on).to_vector<float>();
        test::require(general.size() == got.size(), "gemm result size");
        for (std::size_t i = 0; i < got.size(); ++i)
            test::require(std::abs(general[i] - got[i]) < 1e-4f, "general gemm agrees");
    }
}
void exercise(Device d) {
    std::cout << "matrix contract on " << to_string(d) << '\n';
    for (auto shape : {Shape{1, 5, 3}, Shape{3, 1, 7}, Shape{65, 67, 17}, Shape{7, 9, 257}}) {
        const auto m = shape[0], n = shape[1], k = shape[2];
        check(values({m,k}, d), values({k,n}, d, 2), nullptr, 1, 0, false, false, true);
        for (bool ta : {false, true}) for (bool tb : {false, true}) {
            auto a = values(ta ? Shape{k,m} : Shape{m,k}, d);
            auto b = values(tb ? Shape{n,k} : Shape{k,n}, d, 2);
            auto c = values({m,n}, d, 3);
            check(a, b, &c, -0.75f, 0.5f, ta, tb);
        }
    }
    auto a = values({2,1,7,18}, d).slice(-1, 0, 18, 2);
    auto b = values({1,3,11,9}, d, 2);
    auto bias = values({11}, d, 3);
    check(a, b, &bias, 0.5f, -2.0f, false, true);
    check(values({4,7,9}, d), values({4,9,11}, d, 2), nullptr, 1, 0);
    auto full_c = values({4,7,11}, d, 3);
    check(values({4,7,9}, d), values({9,11}, d, 2), &full_c, 0.75f, -0.5f,
          false, false, false, true);
    auto offset_a = values({9,20}, d).slice(0, 1, 8).slice(1, 1, 19, 2);
    auto offset_b = values({18,13}, d, 2).slice(0, 0, 18, 2).slice(1, 1, 12);
    auto offset_c = values({7,22}, d, 3).slice(1, 0, 22, 2);
    check(offset_a, offset_b, &offset_c, 1.25f, -0.5f);
    check(offset_a, offset_b, nullptr, 1, 0, false, false, true);
    auto zero_a = values({2,3,0}, d), zero_b = values({1,0,5}, d);
    auto zero_bias = values({5}, d, 4);
    check(zero_a, zero_b, &zero_bias, 2, -0.5f);
    check(zero_a, zero_b, nullptr, 1, 0);
    check(values({0,3,4}, d), values({4,5}, d), nullptr, 1, 0);
    auto nan = Tensor::full({7,11}, std::numeric_limits<float>::quiet_NaN(), DType::F32, d);
    check(offset_a, offset_b, &nan, 1, 0);
    if (d.type == DeviceType::CPU)
    for (bool ta : {false, true}) for (bool tb : {false, true}) {
        auto ga = Tensor::ones(ta ? Shape{3,2} : Shape{2,3}, DType::F32, d);
        auto gb = Tensor::ones(tb ? Shape{4,3} : Shape{3,4}, DType::F32, d);
        auto gc = Tensor::ones({2,4}, DType::F32, d);
        ga.set_requires_grad(true); gb.set_requires_grad(true); gc.set_requires_grad(true);
        sum(gemm(ga, gb, 0.5f, &gc, -2, ta, tb, test::execution_on(d))).backward();
        for (float v : ga.grad().to_vector<float>()) test::require(v == 2, "gemm dA");
        for (float v : gb.grad().to_vector<float>()) test::require(v == 1, "gemm dB");
        for (float v : gc.grad().to_vector<float>()) test::require(v == -2, "gemm dC");
    }
    // Replace and destroy intermediate tensors before the final readback.
    auto chain = values({7,7}, d);
    auto weight = values({7,7}, d, 2);
    auto expected = chain.to_vector<float>();
    const auto w = weight.to_vector<float>();
    observe::TraceCollector trace;
    for (int step = 0; step < 12; ++step) {
        std::vector<float> next(49);
        for (int i = 0; i < 7; ++i) for (int j = 0; j < 7; ++j) {
            double x = 0;
            for (int q = 0; q < 7; ++q) x += double(expected[i*7+q]) * w[q*7+j];
            next[i*7+j] = float(x * 0.125);
        }
        expected = next;
        chain = gemm(chain, weight, 0.125f, nullptr, 0, false, false, test::execution_on(d));
    }
    trace.stop();
    for (const auto& event : trace.records()) {
        test::require(event.name != "Tensor::copy_to_host" && event.name != "vk::readback" &&
                      event.name != "vk::upload" && event.name != "vk::wait",
                      "no host transfers or waits between matrix chain ops");
    }
    const auto result = chain.to_vector<float>();
    for (int i = 0; i < 49; ++i)
        test::require(std::abs(result[i] - expected[i]) < 1e-5, "GPU chain buffer lifetime");
}
}
int main(int argc, char** argv) {
    return test::run("gpu_matrix_test", [&] {
        bool require_gpus = false, require_validation = false;
        for (int i = 1; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "--require-gpus") require_gpus = true;
            else if (option == "--require-validation") require_validation = true;
            else throw std::invalid_argument("unknown matrix test option: " + option);
        }
        bool cuda = false, vulkan = false;
        for (auto d : list_devices()) {
            if (d.type == DeviceType::Metal) continue;
#ifdef MF_MATRIX_VULKAN
            if (d.type == DeviceType::Vulkan && require_validation) {
                test::require(vk::sync_validation_enabled(), "synchronization validation required");
                std::cout << "Vulkan synchronization validation enabled\n";
            }
#endif
            exercise(d);
            cuda |= d.type == DeviceType::CUDA;
            vulkan |= d.type == DeviceType::Vulkan;
        }
        if (require_gpus) test::require(cuda && vulkan, "strict run requires CUDA and Vulkan hardware");
        if (require_validation) test::require(vulkan, "validation run requires Vulkan hardware");
#ifdef MF_MATRIX_VULKAN
        test::require(vk::validation_errors() == 0, "Vulkan validation errors");
        std::cout << "Vulkan validation errors: " << vk::validation_errors() << '\n';
#endif
    });
}
