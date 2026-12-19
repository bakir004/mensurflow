#include "backends/cpu/threads.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/loss_extended.hpp"
#include "test_util.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <vector>

namespace mf = mensurflow;
namespace cpu = mf::cpu;
namespace ref = reference::loss_extended;

namespace {

using mf::Execution;
using mf::Reduction;
using mf::Tensor;

template <typename Loss>
void check_reductions(Loss&& loss, const std::vector<float>& expected, const mf::Shape& shape) {
    const auto output = loss(Reduction::None);
    test::require(output.shape() == shape, "unreduced loss shape");
    test::require(test::matches_f32(output.template to_vector<float>(), expected, 2e-6f),
                  "unreduced loss values");
    const auto sum = loss(Reduction::Sum);
    const double total = std::accumulate(expected.begin(), expected.end(), 0.0);
    test::require(sum.shape().empty() &&
                      test::close_f32(sum.template item<float>(), static_cast<float>(total), 2e-6f),
                  "loss sum");
    const auto mean = loss(Reduction::Mean);
    test::require(mean.shape().empty() &&
                      test::close_f32(mean.template item<float>(),
                                      static_cast<float>(total / expected.size()), 2e-6f),
                  "loss mean");
}

void check_pair_losses() {
    const auto x = Tensor::from_vector<float>({0, -1, 0.25f, -3, -4, 2}, {2, 3}).transpose(0, 1);
    const auto target = Tensor::from_vector<float>({0, 1, 0.5f}, {3, 1}).expand({3, 2});
    const auto a = x.to_vector<float>();
    const auto b = target.to_vector<float>();
    for (float delta : {0.5f, 1.0f, 2.0f}) {
        std::vector<float> expected;
        for (std::size_t i = 0; i < a.size(); ++i) {
            expected.push_back(static_cast<float>(ref::huber(a[i], b[i], delta)));
        }
        check_reductions([&](Reduction r) { return mf::huber_loss(x, target, r, delta); },
                         expected, x.shape());
    }
    for (float beta : {0.0f, 0.5f, 2.0f}) {
        std::vector<float> expected;
        for (std::size_t i = 0; i < a.size(); ++i) {
            expected.push_back(static_cast<float>(ref::smooth_l1(a[i], b[i], beta)));
        }
        check_reductions([&](Reduction r) { return mf::smooth_l1_loss(x, target, r, beta); },
                         expected, x.shape());
    }
    for (bool log_target : {false, true}) {
        std::vector<float> expected;
        for (std::size_t i = 0; i < a.size(); ++i) {
            expected.push_back(static_cast<float>(ref::kl_div(a[i], b[i], log_target)));
        }
        check_reductions([&](Reduction r) { return mf::kl_div(x, target, r, log_target); },
                         expected, x.shape());
    }
}

void check_vectorized_losses() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float subnormal = std::numeric_limits<float>::denorm_min();
    const std::vector<float> values = {-1, 0, -2, 1, 0, 0, 0, -3, -4};
    const std::vector<float> probabilities = {0.5f, 0, subnormal, -1, inf, nan, 1, 0.75f, 0.125f};
    const auto x = Tensor::from_vector(values, {9});
    const auto p = Tensor::from_vector(probabilities, {9});
    std::vector<float> kl_expected;
    for (std::size_t i = 0; i < values.size(); ++i) {
        kl_expected.push_back(static_cast<float>(ref::kl_div(values[i], probabilities[i], false)));
    }
    const auto kl = mf::kl_div(x, p, Reduction::None).to_vector<float>();
    test::require(test::matches_f32(kl, kl_expected, 1e-6f), "KL vector and tail values");

    const std::vector<float> row = {2, -4, -3, -2, 1, 0, -90, -100, -0.5f};
    const auto logits = Tensor::from_vector(row, {1, 9});
    const auto labels = Tensor::from_vector<std::int64_t>({0}, {1});
    for (float smoothing : {0.0f, 0.25f, 1.0f}) {
        const float expected = static_cast<float>(ref::cross_entropy(row, 0, smoothing));
        check_reductions([&](Reduction r) { return mf::cross_entropy(logits, labels, r, smoothing); },
                         {expected}, {1});
    }
}

void check_classification() {
    const auto logits = Tensor::from_vector<float>({-1, 4, 1, 4, 2, 3}, {3, 2}).transpose(0, 1);
    const auto labels = Tensor::from_vector<std::int64_t>({2, 0}, {2});
    const auto log_probs = mf::log_softmax(logits, -1);
    const auto log_values = log_probs.to_vector<float>();
    check_reductions([&](Reduction r) { return mf::nll_loss(log_probs, labels, r); },
                     {-log_values[2], -log_values[3]}, {2});
    test::require(mf::accuracy(logits, labels).item<float>() == 1.0f, "accuracy first tie");
    const auto wrong = Tensor::from_vector<std::int64_t>({2, 1}, {2});
    test::require(mf::accuracy(logits, wrong).item<float>() == 0.5f, "accuracy fraction");

    const auto packed = logits.to_vector<float>();
    const std::vector<float> row0(packed.begin(), packed.begin() + 3);
    const std::vector<float> row1(packed.begin() + 3, packed.end());
    for (float smoothing : {0.0f, 0.2f, 1.0f}) {
        const std::vector<float> expected{static_cast<float>(ref::cross_entropy(row0, 2, smoothing)),
                                          static_cast<float>(ref::cross_entropy(row1, 0, smoothing))};
        check_reductions([&](Reduction r) { return mf::cross_entropy(logits, labels, r, smoothing); },
                         expected, {2});
        const auto grad = mf::cross_entropy_backward(logits, labels, Tensor::ones({}),
                                                      Reduction::Mean, smoothing).to_vector<float>();
        auto trainable = logits.contiguous();
        trainable.set_requires_grad(true);
        mf::cross_entropy(trainable, labels, Reduction::Mean, smoothing).backward();
        test::require(test::matches_f32(trainable.grad().to_vector<float>(), grad),
                      "smoothed cross_entropy autograd");
        const auto probabilities = mf::softmax(logits, -1).to_vector<float>();
        for (std::size_t i = 0; i < grad.size(); ++i) {
            const float label = (i == 2 || i == 3) ? 1.0f : 0.0f;
            const float expected_grad =
                (probabilities[i] - (label * (1.0f - smoothing) + smoothing / 3.0f)) / 2.0f;
            test::require(std::abs(grad[i] - expected_grad) <= 1e-7f, "smoothed cross_entropy gradient");
        }
    }
    test::require(mf::cross_entropy(logits, labels, Reduction::Mean, Execution::CPU).item<float>()
                      == mf::cross_entropy(logits, labels, Reduction::Mean, 0.0f).item<float>(),
                  "existing cross_entropy API");
    const auto extreme = Tensor::from_vector<float>({10000, 9998}, {1, 2});
    const auto label = Tensor::from_vector<std::int64_t>({0}, {1});
    test::require(test::close_f32(mf::cross_entropy(extreme, label, Reduction::Mean, 0.2f).item<float>(),
                                  static_cast<float>(std::log1p(std::exp(-2.0)) + 0.2), 2e-6f),
                  "stable smoothing on large logits");
}

void check_empty_and_errors() {
    const auto empty = Tensor::empty({0, 3});
    const auto labels = Tensor::empty({0}, mf::DType::I64);
    test::require(mf::nll_loss(empty, labels, Reduction::None).shape() == mf::Shape({0}), "empty nll shape");
    test::require(mf::nll_loss(empty, labels, Reduction::Sum).item<float>() == 0.0f, "empty nll sum");
    test::require(std::isnan(mf::nll_loss(empty, labels).item<float>()), "empty nll mean");
    test::require(std::isnan(mf::accuracy(empty, labels).item<float>()), "empty accuracy");
    test::require(std::isnan(mf::huber_loss(empty, empty).item<float>()), "empty huber mean");
    test::require(mf::smooth_l1_loss(empty, empty, Reduction::Sum).item<float>() == 0.0f, "empty smooth L1 sum");
    test::require(mf::kl_div(empty, empty, Reduction::None).shape() == empty.shape(), "empty KL shape");
    test::require(std::isnan(mf::cross_entropy(empty, labels, Reduction::Mean, 0.2f).item<float>()),
                  "empty smoothed mean");
    test::require_throws<std::invalid_argument>(
        [&] { mf::huber_loss(empty, empty, Reduction::None, 0.0f); }, "delta must be positive");
    test::require_throws<std::invalid_argument>(
        [&] { mf::smooth_l1_loss(empty, empty, Reduction::None, -1.0f); }, "beta must be nonnegative");
    test::require_throws<std::invalid_argument>(
        [&] { mf::cross_entropy(empty, labels, Reduction::None, 1.01f); }, "invalid label smoothing");
    test::require_throws<std::invalid_argument>(
        [&] { mf::kl_div(empty, Tensor::empty({3, 0})); }, "target shape");
    const auto invalid = Tensor::from_vector<std::int64_t>({3}, {1});
    const auto x = Tensor::empty({1, 3});
    test::require_throws<std::invalid_argument>([&] { mf::nll_loss(x, invalid); }, "nll label range");
    test::require_throws<std::invalid_argument>([&] { mf::accuracy(x, invalid); }, "accuracy label range");
}

void check_thread_counts() {
    const int original = cpu::max_threads();
    for (const std::int64_t n : {32767, 32768, 32769, 65537}) {
        const auto x = Tensor::full({n, 2}, -0.25f);
        const auto target = Tensor::full({n, 2}, 0.125f);
        const auto labels = Tensor::zeros({n}, mf::DType::I64);
        for (auto r : {Reduction::None, Reduction::Sum, Reduction::Mean}) {
            const auto compute = [&] {
                return std::vector<Tensor>{mf::huber_loss(x, target, r),
                    mf::smooth_l1_loss(x, target, r), mf::kl_div(x, target, r),
                    mf::nll_loss(x, labels, r), mf::cross_entropy(x, labels, r, 0.4f),
                    mf::accuracy(x, labels)};
            };
            cpu::set_max_threads(1);
            const auto serial = compute();
            for (int threads : {2, 3, std::max(2, std::min(original, 8))}) {
                cpu::set_max_threads(threads);
                const auto parallel = compute();
                for (std::size_t i = 0; i < serial.size(); ++i) {
                    test::require(test::matches_f32(parallel[i].to_vector<float>(),
                                                    serial[i].to_vector<float>()),
                                  "loss result must be independent of the thread count");
                }
            }
        }
    }
    cpu::set_max_threads(original);
}

} // namespace

int main() {
    return test::run("loss_extended_test", [] {
        check_pair_losses();
        check_classification();
        check_vectorized_losses();
        check_empty_and_errors();
        check_thread_counts();
    });
}
