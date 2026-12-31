// Calls dot, matmul and gemm the wrong way, one mistake at a time, and prints what the library says.
// Every call here is rejected by the checks before any kernel runs. C++ only: PyTorch's messages for the
// same mistakes differ, so there is nothing to compare.
#include <mensurflow.hpp>

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <vector>

namespace mf = mensurflow;

struct Mistake {
    const char* what; // the mistake, in words
    std::function<void()> call;
};

int main(int argc, char** argv) {
    mf::init(argc, argv);

    const mf::Tensor v3 = mf::zeros({3});
    const mf::Tensor v4 = mf::zeros({4});
    const mf::Tensor a = mf::zeros({2, 3});
    const mf::Tensor b = mf::zeros({3, 4});
    const mf::Tensor wrong_b = mf::zeros({4, 3});
    const mf::Tensor never_assigned;

    const std::vector<Mistake> mistakes = {
        // dot
        {"dot of vectors with different lengths", [&] { mf::dot(v3, v4); }},
        {"dot of a matrix", [&] { mf::dot(a, v3); }},
        {"dot of a tensor that was never assigned", [&] { mf::dot(never_assigned, v3); }},
        {"dot with threads outside the list", [&] { mf::dot(v3, v3, {.device = mf::cpu(), .threads = 100}); }},
        {"dot with autotune and fixed items", [&] { mf::dot(v3, v3, {.autotune = true, .items = 8}); }},
        {"dot on a device this machine lacks", [&] { mf::dot(v3, v3, {.device = mf::cuda(7)}); }},

        // matmul
        {"matmul with inner sizes that differ", [&] { mf::matmul(a, wrong_b); }},
        {"matmul of a vector", [&] { mf::matmul(v3, b); }},
        {"matmul with a tile outside the list", [&] { mf::matmul(a, b, {.device = mf::cpu(), .tiles = {.bm = 100}}); }},

        // gemm
        {"gemm whose transpose breaks the inner sizes", [&] { mf::gemm(a, b, nullptr, {.trans_a = true}); }},
        {"gemm with C of the wrong shape", [&] { mf::gemm(a, b, &a, {.beta = 1}); }},
        {"gemm with beta but no C", [&] { mf::gemm(a, b, nullptr, {.beta = 0.5f}); }},
        {"gemm with tiles on the CPU, which has none", [&] { mf::gemm(a, b, nullptr, {}, {.device = mf::cpu(), .tiles = {.bk = 16}}); }},
        {"gemm with a Vulkan-only tile on the CPU", [&] { mf::gemm(a, b, nullptr, {}, {.device = mf::cpu(), .tiles = {.tm = 4}}); }},
        {"gemm with threads on Metal", [&] { mf::gemm(a, b, nullptr, {}, {.device = mf::metal(0), .threads = 1}); }},
        {"gemm with autotune and a fixed thread count",
         [&] { mf::gemm(a, b, nullptr, {}, {.autotune = true, .threads = 1}); }},
        {"gemm with tiles on Metal, where MPS chooses its own",
         [&] { mf::gemm(a, b, nullptr, {}, {.device = mf::metal(0), .tiles = {.bm = 64}}); }},
    };

    int rejected = 0;
    for (const Mistake& m : mistakes) {
        std::printf("%s\n", m.what);
        try {
            m.call();
            std::printf("  !! accepted\n\n");
        } catch (const std::invalid_argument& e) {
            ++rejected;
            std::printf("  -> %s\n\n", e.what());
        } catch (const std::exception& e) {
            std::printf("  !! got past the checks: %s\n\n", e.what());
        }
    }
    std::printf("%d of %zu mistakes rejected by the checks\n", rejected, mistakes.size());
    return rejected == int(mistakes.size()) ? 0 : 1;
}
