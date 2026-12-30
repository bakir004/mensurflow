#include "mensurflow/mensurflow.hpp"
#include "reference/extrema_cases.hpp"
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

void check_axis(const Tensor& x, int axis, bool keepdim) {
    const Device d = x.device();
    const auto on = test::execution_on(d);
    const std::string label = to_string(x.shape()) + " axis " + std::to_string(axis) +
                              (keepdim ? " keepdim" : " squeeze");
    const int a = axis < 0 ? axis + x.dim() : axis;
    const auto width = x.size(a);
    Shape shape = x.shape();
    if (keepdim) {
        shape[a] = 1;
    } else {
        shape.erase(shape.begin() + a);
    }
    // Independent reference in logical order, including broadcast and sliced inputs.
    const auto host = x.to_vector<float>();
    std::int64_t inner = 1;
    for (int i = a + 1; i < x.dim(); ++i)
        inner *= x.size(i);
    std::vector<double> sums(numel(shape), 0.0);
    for (std::int64_t i = 0; i < x.numel(); ++i) {
        sums[i / (width * inner) * inner + i % inner] += host[i];
    }
    for (bool average : {false, true}) {
        if (width == 0 && average) {
            test::require_throws<std::invalid_argument>([&] { mean(x, axis, keepdim, on); },
                                                        label + " empty mean");
            continue;
        }
        const auto before = stream_stats(d);
        const Tensor y = average ? mean(x, axis, keepdim, on) : sum(x, axis, keepdim, on);
        const auto after = stream_stats(d);
        if (d.type == DeviceType::CUDA) {
            test::require(after.dispatches == before.dispatches + 1 &&
                              after.waits == before.waits && after.transfers == before.transfers,
                          label + " stays on CUDA");
        }
        test::require(y.device() == d && y.shape() == shape && y.dtype() == DType::F32, label);
        const auto got = y.to_vector<float>();
        for (std::size_t i = 0; i < sums.size(); ++i) {
            const float want = static_cast<float>(sums[i] / (average ? width : 1));
            if (!(std::isnan(want) ? std::isnan(got[i]) : got[i] == want)) {
                throw std::runtime_error(label + (average ? " mean" : " sum") + " at " +
                                         std::to_string(i));
            }
        }
    }
}

void axis_cases(Device d) {
    std::vector<float> values(3 * 513 * 5);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(static_cast<int>(i % 37) - 15) / 16.0f;
    }
    values[512 * 5 + 3] = std::numeric_limits<float>::quiet_NaN();
    const Tensor x = Tensor::from_vector(values, {3, 513, 5}, d);
    for (bool keep : {false, true}) {
        check_axis(x, 0, keep);
        check_axis(x, -2, keep);
        check_axis(x.transpose(0, 2), 1, keep);
        check_axis(x.slice(1, 1, 513, 2), -1, keep);
        check_axis(x.slice(1, 1, 513, 2), 1, keep);
        check_axis(x.slice(0, 0, 1).expand({4, 513, 5}), 0, keep);
        check_axis(Tensor::from_vector<float>({2, 3, 5}, {3}, d), -1, keep);
        check_axis(Tensor::empty({2, 0, 3}, DType::F32, d), 1, keep);
        check_axis(Tensor::empty({0, 2}, DType::F32, d), 1, keep);
    }
    // Exercise a second line in the same block after the launch grid reaches its cap.
    check_axis(Tensor::from_vector<float>({2, 3}, {1, 2}, d).expand({65537, 2}), 1, false);
    test::require_throws<std::invalid_argument>([&] { sum(x, -4); }, "axis below range");
    test::require_throws<std::invalid_argument>([&] { mean(x, 3); }, "axis above range");
}

void extrema_cases(Device d) {
    const auto on = test::execution_on(d);
    auto check_extrema = [&](const Tensor& x, float hi, float lo, const std::string& name) {
        const auto before = stream_stats(d);
        const Tensor high = max(x, on);
        const Tensor low = min(x, on);
        const auto after = stream_stats(d);
        if (d.type == DeviceType::CUDA) {
            test::require(after.dispatches == before.dispatches + 2 &&
                              after.waits == before.waits && after.transfers == before.transfers,
                          name + " stays on CUDA");
        }
        auto scalar = [&](const Tensor& t, float want, const std::string& op) {
            test::require(t.device() == d && t.dim() == 0 && t.dtype() == DType::F32, name + op);
            test::require(reference::same_extremum(t.item<float>(), want), name + op);
        };
        scalar(high, hi, " max");
        scalar(low, lo, " min");
    };
    for (const auto& c : reference::extrema_cases()) {
        const auto x = Tensor::from_vector(c.input, {static_cast<std::int64_t>(c.input.size())}, d);
        check_extrema(x, c.maximum, c.minimum, c.name);
    }
    const auto x = Tensor::from_vector<float>({99, 7, -100, -4, 100, 3}, {1, 6}, d);
    check_extrema(x.slice(1, 1, 6, 2).expand({257, 3}).transpose(0, 1), 7, -4, "strided view");
    const Tensor empty = Tensor::empty({0}, DType::F32, d);
    test::require_throws<std::invalid_argument>([&] { max(empty, on); }, "empty max");
    test::require_throws<std::invalid_argument>([&] { min(empty, on); }, "empty min");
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
                std::cout << "sum, mean, max and min on " << to_string(d) << '\n';
                cases(d);
                axis_cases(d);
                extrema_cases(d);
                cuda |= d.type == DeviceType::CUDA;
            }
        }
        test::require(argc == 1 || cuda, "--require-cuda: no CUDA device");
    });
}
