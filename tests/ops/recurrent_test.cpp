#include "backends/cpu/threads.hpp"
#include "gradient_check.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/recurrent.hpp"
#include "test_util.hpp"

using namespace mensurflow;

namespace {
Tensor run(int gates, const std::vector<Tensor>& a) {
    if (gates == 1)
        return rnn_cell(a[0], a[1], a[3], a[4], &a[5], &a[6]);
    if (gates == 3)
        return gru_cell(a[0], a[1], a[3], a[4], &a[5], &a[6]);
    const auto y = lstm_cell(a[0], a[1], a[2], a[3], a[4], &a[5], &a[6]);
    return add(y.hidden, y.cell); // both returned states contribute gradients
}

void cells() {
    for (int gates : {1, 3, 4}) {
        for (int batch : {1, 3}) {
            constexpr int inputs = 5, hidden = 7;
            const std::vector<Shape> shapes{{batch, inputs},          {batch, hidden},
                                            {batch, hidden},          {gates * hidden, inputs},
                                            {gates * hidden, hidden}, {gates * hidden},
                                            {gates * hidden}};
            std::vector<Tensor> a;
            std::vector<std::vector<float>> v;
            for (std::size_t k = 0; k < shapes.size(); ++k) {
                v.push_back(test::random_values(numel(shapes[k]), unsigned(k + 10), -0.4f, 0.4f));
                a.push_back(Tensor::from_vector(v.back(), shapes[k]));
            }
            for (int threads : {1, 2, 12, 24}) {
                cpu::set_max_threads(threads);
                for (bool bias : {false, true}) {
                    const auto want = reference::recurrent(
                        gates, batch, inputs, hidden, v[0], v[1], v[2], v[3], v[4],
                        bias ? v[5] : std::vector<float>{}, bias ? v[6] : std::vector<float>{});
                    const Tensor* bi = bias ? &a[5] : nullptr;
                    const Tensor* bh = bias ? &a[6] : nullptr;
                    Tensor y;
                    if (gates == 1)
                        y = rnn_cell(a[0], a[1], a[3], a[4], bi, bh);
                    if (gates == 3)
                        y = gru_cell(a[0], a[1], a[3], a[4], bi, bh);
                    if (gates == 4) {
                        const auto state = lstm_cell(a[0], a[1], a[2], a[3], a[4], bi, bh);
                        y = state.hidden;
                        test::require_close(state.cell.to_vector<float>(), want.cell, 2e-6, 2e-6,
                                            "LSTM cell");
                    }
                    test::require_close(y.to_vector<float>(), want.hidden, 2e-6, 2e-6,
                                        "cell forward");
                }
            }
            // Every differentiable argument, including both biases and the cell state.
            cpu::set_max_threads(2);
            for (std::size_t k = 0; k < a.size(); ++k) {
                if (k == 2 && gates != 4)
                    continue;
                auto tracked = a;
                tracked[k] = Tensor::from_vector(v[k], shapes[k]);
                tracked[k].set_requires_grad(true);
                const auto weights = test::random_values(batch * hidden, 77);
                test::weighted_loss(run(gates, tracked), weights).backward();
                const auto numeric = test::numeric_gradient(
                    [&](const std::vector<float>& values) {
                        auto changed = a;
                        changed[k] = Tensor::from_vector(values, shapes[k]);
                        return run(gates, changed).to_vector<float>();
                    },
                    v[k], weights, 1e-3f);
                test::require_close(tracked[k].grad().to_vector<float>(), numeric, 3e-4, 3e-3,
                                    "cell gradient");
            }
            // Strided x and weights must retain the same values.
            auto strided = a;
            strided[0] = a[0].transpose(0, 1).contiguous().transpose(0, 1);
            strided[3] = a[3].transpose(0, 1).contiguous().transpose(0, 1);
            test::require_close(run(gates, strided).to_vector<float>(),
                                run(gates, a).to_vector<float>(), 2e-6, 2e-6, "strided cell");
        }
    }
}

void errors() {
    auto x = Tensor::ones({2, 3}), h = Tensor::ones({2, 4});
    auto wi = Tensor::ones({4, 3}), wh = Tensor::ones({4, 4});
    test::require_throws<std::invalid_argument>([&] { rnn_cell(x, h, wh, wh); },
                                                "bad input weights");
    test::require_throws<std::invalid_argument>([&] { gru_cell(x, h, wi, wh); }, "bad gate count");
    test::require_throws<std::invalid_argument>([&] { rnn_cell(Tensor{}, h, wi, wh); },
                                                "undefined");
    auto bias = Tensor::ones({1, 4});
    test::require_throws<std::invalid_argument>([&] { rnn_cell(x, h, wi, wh, &bias); },
                                                "bad bias rank");
    auto empty = rnn_cell(Tensor::empty({0, 3}), Tensor::empty({0, 4}), wi, wh);
    test::require(empty.shape() == Shape({0, 4}), "empty batch");
}
} // namespace

int main() {
    return test::run("recurrent", [] {
        cells();
        errors();
    });
}
