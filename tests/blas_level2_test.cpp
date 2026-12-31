// BLAS level 1 and 2 and the batched GEMM, against hand-computed results on every device. Public header only.
#include <mensurflow.hpp>
#include <cmath>
#include <cstdio>
#include <vector>
namespace mf = mensurflow;
int main() {
    int bad = 0;
    for (mf::Device d : mf::list_devices()) {
        auto on = [&](std::vector<float> v, mf::Shape s) { return mf::to(mf::tensor(v, s), d); };
        const auto a = on({1, 2, 3, 4, 5, 6}, {2, 3});
        auto mv = mf::to_vector(mf::matvec(a, on({1, 0, -1}, {3})));
        auto tv = mf::to_vector(mf::gemv(a, on({1, 1}, {2}), nullptr, {.alpha = 2, .trans_a = true}));
        auto y = on({10, 20}, {2});
        auto gy = mf::to_vector(mf::gemv(a, on({1, 1, 1}, {3}), &y, {.alpha = 1, .beta = 0.5f}));
        auto g = mf::to_vector(mf::ger(2, on({1, 2}, {2}), on({1, 0, 3}, {3}), a));
        auto b = mf::to_vector(mf::gemm_strided_batched(on({1, 2, 3, 4, 1, 0, 0, 1}, {2, 2, 2}), on({1, 1, 1, 1, 5, 6, 7, 8}, {2, 2, 2})));
        auto s = mf::to_vector(mf::scal(3, on({1, -2}, {2})));
        float as = mf::item(mf::asum(on({1, -2, 3}, {3}))), n2 = mf::item(mf::nrm2(on({3, 4}, {2})));
        bool ok = mv == std::vector<float>{-2, -2} && tv == std::vector<float>{10, 14, 18} && gy == std::vector<float>{11, 25} &&
                  g == std::vector<float>{3, 2, 9, 8, 5, 18} && b == std::vector<float>{3, 3, 7, 7, 5, 6, 7, 8} &&
                  s == std::vector<float>{3, -6} && as == 6 && n2 == 5;
        std::printf("%-9s %s\n", mf::name(d).c_str(), ok ? "ok" : "WRONG");
        bad += !ok;
    }
    if (bad == 0) {
        std::printf("blas level 1 and 2: all checks passed\n");
    }
    return bad;
}
