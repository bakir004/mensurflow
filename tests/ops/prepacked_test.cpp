#include "backends/cpu/threads.hpp"
#include "gradient_check.hpp"
#include "mensurflow/mensurflow.hpp"
#include "test_util.hpp"

using namespace mensurflow;

int main() {
    return test::run("prepacked matmul", [] {
        auto weight = Tensor::from_vector(test::random_values(67 * 35, 1), {67, 35});
        const auto rhs = weight.transpose(0, 1);
        PrepackedMatrix packed(rhs);
        auto shared = packed;
        for (int rows : {0, 1, 2, 3, 4, 5, 16, 64}) {
            auto a =
                Tensor::from_vector(test::random_values(rows * 35, 2), {35, rows}).transpose(0, 1);
            const auto want = matmul(a, rhs).to_vector<float>();
            for (int threads : {1, 6, 12, 24}) {
                cpu::set_max_threads(threads);
                test::require_close(matmul(a, shared).to_vector<float>(), want, 2e-5, 2e-5,
                                    "prepacked API strided A/B");
            }
        }
        auto a = Tensor::ones({3, 35});
        const auto saved = matmul(a, packed).to_vector<float>();
        weight.copy_from(Tensor::zeros(weight.shape()));
        test::require_close(matmul(a, packed).to_vector<float>(), saved, 0, 0,
                            "immutable snapshot");
        test::require_throws<std::invalid_argument>([&] { matmul(a, packed, Execution::GPU); },
                                                    "GPU");
        test::require_throws<std::invalid_argument>([&] { matmul(Tensor::ones({3, 34}), packed); },
                                                    "inner dimension");
        test::require_throws<std::invalid_argument>([] { PrepackedMatrix p(Tensor::ones({0, 3})); },
                                                    "empty B");
        test::require_throws<std::invalid_argument>([] { PrepackedMatrix p(Tensor{}); },
                                                    "undefined B");
        a.set_requires_grad();
        test::require_throws<std::invalid_argument>([&] { matmul(a, packed); }, "input gradients");
        weight.set_requires_grad();
        test::require_throws<std::invalid_argument>([&] { PrepackedMatrix p(weight); },
                                                    "weight gradients");
    });
}
