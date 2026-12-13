// API timings (allocation included), matched by reference/recurrent.py.
#include "backends/cpu/threads.hpp"
#include "bench.hpp"
#include "core/tensor_access.hpp"
#include "mensurflow/mensurflow.hpp"

#include <chrono>
#include <functional>
#include <iomanip>
#include <iostream>
#include <thread>

using namespace mensurflow;

namespace {
Tensor values(const Shape& shape, int seed) {
    std::vector<float> v(numel(shape));
    for (std::size_t i = 0; i < v.size(); ++i)
        v[i] = float((i * 17 + seed * 13) % 101) / 100.0f - 0.5f;
    return Tensor::from_vector(v, shape);
}

// Literal GRU equation, retained as the optimization baseline.
Tensor literal_gru(const std::vector<Tensor>& a) {
    const auto width = a[1].size(1);
    auto gi = add(matmul(a[0], a[3].transpose(0, 1)), a[5]);
    auto gh = add(matmul(a[1], a[4].transpose(0, 1)), a[6]);
    auto gate = [&](const Tensor& x, int g) { return x.slice(1, g * width, (g + 1) * width); };
    auto r = sigmoid(add(gate(gi, 0), gate(gh, 0)));
    auto z = sigmoid(add(gate(gi, 1), gate(gh, 1)));
    auto n = tanh(add(gate(gi, 2), mul(r, gate(gh, 2))));
    return add(mul(sub(Tensor::ones(z.shape()), z), n), mul(z, a[1]));
}

void vector_json(const Tensor& t) {
    std::cout << '[';
    bool first = true;
    for (float v : t.to_vector<float>()) {
        if (!first)
            std::cout << ',';
        first = false;
        std::cout << v;
    }
    std::cout << ']';
}

std::vector<Tensor> arguments(int gates, int batch, int inputs, int hidden) {
    std::vector<Shape> shapes{{batch, inputs},          {batch, hidden},          {batch, hidden},
                              {gates * hidden, inputs}, {gates * hidden, hidden}, {gates * hidden},
                              {gates * hidden}};
    std::vector<Tensor> a;
    for (int i = 0; i < 7; ++i)
        a.push_back(values(shapes[i], i + 1));
    return a;
}

Tensor cell(int gates, const std::vector<Tensor>& a, Tensor& state) {
    if (gates == 1)
        return rnn_cell(a[0], a[1], a[3], a[4], &a[5], &a[6]);
    if (gates == 3)
        return gru_cell(a[0], a[1], a[3], a[4], &a[5], &a[6]);
    const auto result = lstm_cell(a[0], a[1], a[2], a[3], a[4], &a[5], &a[6]);
    state = result.cell;
    return result.hidden;
}

void verify() {
    cpu::set_max_threads(2);
    std::cout << std::setprecision(9) << '[';
    bool first = true;
    for (int gates : {1, 3, 4}) {
        auto a = arguments(gates, 3, 5, 7);
        for (int i = 0; i < 7; ++i)
            if (i != 2 || gates == 4)
                a[i].set_requires_grad();
        Tensor state;
        auto out = cell(gates, a, state);
        sum(gates == 4 ? add(out, state) : out).backward();
        if (!first)
            std::cout << ',';
        first = false;
        std::cout << "{\"gates\":" << gates << ",\"output\":";
        vector_json(out);
        if (gates == 4) {
            std::cout << ",\"state\":";
            vector_json(state);
        }
        std::cout << ",\"grads\":[";
        for (int i = 0; i < 7; ++i) {
            if (i)
                std::cout << ',';
            if (i == 2 && gates != 4)
                std::cout << "null";
            else
                vector_json(a[i].grad());
        }
        std::cout << "]}";
    }
    for (int groups : {1, 4}) {
        auto x = values({2, 4, 5}, 1), w = values({4, 4 / groups, 3}, 2), b = values({4}, 3);
        x.set_requires_grad();
        w.set_requires_grad();
        b.set_requires_grad();
        const auto out = conv_transpose1d(x, w, &b, 2, 1, 1, 2, groups);
        sum(out).backward();
        std::cout << ",{\"conv_groups\":" << groups << ",\"output\":";
        vector_json(out);
        std::cout << ",\"grads\":[";
        vector_json(x.grad());
        std::cout << ',';
        vector_json(w.grad());
        std::cout << ',';
        vector_json(b.grad());
        std::cout << "]}";
    }
    std::cout << "]\n";
}
} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--verify") {
        verify();
        return 0;
    }
    bench::Config config;
    config.slow_repeats = 9;
    bench::print_header("Recurrent cells and conv_transpose1d API", config);
    bench::Table table("GFLOP/s");
    table.section("allocation included; literal GRU is the baseline");
    for (int batch : {1, 4, 32})
        for (int gates : {1, 3, 4}) {
            const int inputs = 128, hidden = 128;
            auto a = arguments(gates, batch, inputs, hidden);
            Tensor output, state;
            cpu::set_max_threads(1);
            output = cell(gates, a, state);
            const auto want = output.to_vector<float>();
            if (gates == 3) {
                const auto literal = literal_gru(a).to_vector<float>();
                bench::check_close(want.data(), literal.data(), want.size(), 2e-5, "GRU rewrite");
            }
            for (int threads : {1, 6, 12, 24})
                for (int variant = 0; variant < (gates == 3 ? 2 : 1); ++variant) {
                    cpu::set_max_threads(threads);
                    auto run = [&] { output = variant ? literal_gru(a) : cell(gates, a, state); };
                    run();
                    bench::check_close(want.data(), detail::TensorAccess::data<float>(output),
                                       want.size(), 2e-5, "cell threads");
                    std::this_thread::sleep_for(std::chrono::milliseconds(500));
                    const auto sample = bench::measure(config, run, [&] {
                        return bench::checksum(detail::TensorAccess::data<float>(output),
                                               output.numel());
                    });
                    const std::string name = (gates == 1   ? "rnn"
                                              : gates == 3 ? "gru"
                                                           : "lstm") +
                                             std::string(" b") + std::to_string(batch);
                    table.row(name, variant ? "literal" : "api", std::to_string(threads), sample,
                              2.0 * batch * gates * hidden * (inputs + hidden));
                }
        }
    for (int groups : {1, 4}) {
        auto x = values({4, 16, 128}, 1), w = values({16, 16 / groups, 3}, 2), b = values({16}, 3);
        Tensor output;
        cpu::set_max_threads(1);
        auto run = [&] { output = conv_transpose1d(x, w, &b, 2, 1, 1, 1, groups); };
        run();
        const auto want = output.to_vector<float>();
        for (int threads : {1, 6, 12, 24}) {
            cpu::set_max_threads(threads);
            run();
            bench::check_close(want.data(), detail::TensorAccess::data<float>(output), want.size(),
                               1e-5, "conv threads");
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            const auto s = bench::measure(config, run, [&] {
                return bench::checksum(detail::TensorAccess::data<float>(output), output.numel());
            });
            table.row("transpose1d g" + std::to_string(groups), "api", std::to_string(threads), s,
                      2.0 * 4 * 16 * 128 * (16 / groups) * 3);
        }
    }
    table.section("dense inference: B packed once outside timing, API allocation included");
    for (int batch : {1, 4, 16, 64}) {
        auto x = values({batch, 784}, 1), weight = values({512, 784}, 2);
        const auto rhs = weight.transpose(0, 1);
        const PrepackedMatrix packed(rhs);
        Tensor output;
        cpu::set_max_threads(1);
        const auto want = matmul(x, rhs).to_vector<float>();
        for (int threads : {1, 6, 12, 24})
            for (int variant : {0, 1}) {
                cpu::set_max_threads(threads);
                auto run = [&] { output = variant ? matmul(x, packed) : matmul(x, rhs); };
                run();
                bench::check_close(want.data(), detail::TensorAccess::data<float>(output),
                                   want.size(), 1e-4, "prepacked dense");
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                const auto s = bench::measure(config, run, [&] {
                    return bench::checksum(detail::TensorAccess::data<float>(output),
                                           output.numel());
                });
                table.row("dense b" + std::to_string(batch), variant ? "prepacked" : "api",
                          std::to_string(threads), s, 2.0 * batch * 784 * 512);
            }
    }
}
