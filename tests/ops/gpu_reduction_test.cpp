#include "mensurflow/mensurflow.hpp"
#include "test_util.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mensurflow;

namespace {
void check(const Tensor& x, const std::string& label) {
    const Device d = x.device();
    const Execution on = test::execution_on(d);
    const auto host = x.to_vector<float>();
    double total = 0;
    for (float value : host) {
        total += value;
    }
    const auto before = stream_stats(d);
    const Tensor s = sum(x, on);
    const Tensor m = mean(x, on);
    const auto after = stream_stats(d);
    if (d.type == DeviceType::CUDA) {
        test::require(after.dispatches == before.dispatches + 2 && after.waits == before.waits &&
                          after.transfers == before.transfers,
                      label + " stays on CUDA");
    }
    auto scalar = [&](const Tensor& t, float expected, const std::string& op) {
        test::require(t.device() == d && t.dim() == 0 && t.dtype() == DType::F32, label + op);
        const float got = t.item<float>();
        test::require(std::isnan(expected) ? std::isnan(got) : got == expected, label + op);
    };
    scalar(s, static_cast<float>(total), " sum");
    scalar(m, static_cast<float>(total / static_cast<double>(host.size())), " mean");
}

void cases(Device d) {
    for (int n : {1, 255, 256, 257, 1024, 1000003}) {
        std::vector<float> values(n);
        for (int i = 0; i < n; ++i) {
            values[i] = static_cast<float>(i % 23 - 10) / 16.0f;
        }
        const Tensor x = Tensor::from_vector(values, {n}, d);
        check(x, std::to_string(n));
        if (n > 1)
            check(x.slice(0, 1, n, 2), "offset stride two");
    }
    const auto row = Tensor::from_vector<float>({-3, 1, 7}, {1, 3}, d);
    check(row.expand({1001, 3}), "broadcast");
    check(Tensor::from_vector<float>({1, 2, 3, 4, 5, 6}, {2, 3}, d).transpose(0, 1), "transpose");
    const float largest = std::numeric_limits<float>::max();
    check(Tensor::from_vector<float>({largest, largest}, {2}, d), "mean before narrowing");
    std::vector<float> nan(1025, 1.0f);
    nan.back() = std::numeric_limits<float>::quiet_NaN();
    check(Tensor::from_vector(nan, {1025}, d), "NaN in last block");
    const Tensor empty = Tensor::empty({0}, DType::F32, d);
    const auto zero = sum(empty, test::execution_on(d));
    test::require(zero.device() == d && zero.dim() == 0 && zero.item<float>() == 0, "empty sum");
    test::require_throws<std::invalid_argument>([&] { mean(empty, test::execution_on(d)); },
                                                "empty mean");
}
} // namespace

int main(int argc, char** argv) {
    return test::run("gpu_reduction_test", [&] {
        test::require(argc == 1 || (argc == 2 && std::string(argv[1]) == "--require-cuda"),
                      "usage: gpu_reduction_test [--require-cuda]");
        bool cuda = false;
        for (Device d : list_devices()) {
            if (d.type == DeviceType::CPU || d.type == DeviceType::CUDA) {
                std::cout << "sum and mean on " << to_string(d) << '\n';
                cases(d);
                cuda |= d.type == DeviceType::CUDA;
            }
        }
        test::require(argc == 1 || cuda, "--require-cuda: no CUDA device");
    });
}
