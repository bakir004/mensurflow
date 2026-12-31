// The same cases against the old library (main, -DOLD) and the rewrite. Per case: median of 30 calls, each
// followed by a wait, after 0.25 s of warm-up; "streamed" queues 20 calls and waits once (median of 5).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#ifdef OLD
#include <mensurflow/mensurflow.hpp>
namespace mf = mensurflow;
using T = mf::Tensor;
static mf::Device dev;
static T mk(std::vector<int64_t> s, std::vector<float>& v) { return mf::Tensor::from_host(v.data(), mf::Shape(s.begin(), s.end()), mf::DType::F32, {}).to(dev); }
static T mm(const T& a, const T& b) { return mf::matmul(a, b); }
static T dt(const T& a, const T& b) { return mf::dot(a, b); }
static T gab(const T& a, const T& b, const T& c) { return mf::gemm(a, b, 0.5f, &c, 0.25f); }
static T gtb(const T& a, const T& b) { return mf::gemm(a, b, 1.0f, nullptr, 0.0f, false, true); }
static void sync() { mf::synchronize(dev); }
static bool pick(const char* n) { dev = mf::parse_device(n); return mf::device_available(dev); }
#else
#include <mensurflow.hpp>
namespace mf = mensurflow;
using T = mf::Tensor;
static mf::Device dev;
static T mk(std::vector<int64_t> s, std::vector<float>& v) { return mf::to(mf::tensor(v, mf::Shape(s.begin(), s.end())), dev); }
static T mm(const T& a, const T& b) { return mf::matmul(a, b); }
static T dt(const T& a, const T& b) { return mf::dot(a, b); }
static T gab(const T& a, const T& b, const T& c) { return mf::gemm(a, b, &c, {.alpha = 0.5f, .beta = 0.25f}); }
static T gtb(const T& a, const T& b) { return mf::gemm(a, b, nullptr, {.trans_b = true}); }
static void sync() { mf::synchronize(dev); }
static bool pick(const char* n) { dev = mf::parse_device(n); return mf::is_available(dev); }
#endif

static T input(std::vector<int64_t> s, uint32_t seed, float scale) {
    int64_t n = 1; for (auto d : s) n *= d;
    std::vector<float> v(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) { uint32_t h = uint32_t(i + 1) * 2654435761u + seed * 40503u; v[size_t(i)] = (float(h >> 8) / 8388608.0f - 1) * scale; }
    return mk(s, v);
}
using clk = std::chrono::steady_clock;
static double us(clk::time_point a) { return std::chrono::duration<double, std::micro>(clk::now() - a).count(); }
static void run(const char* name, std::function<void()> f) {
    try {
        auto w = clk::now(); for (int i = 0; i < 3 || us(w) < 250000; ++i) { f(); sync(); }
        std::vector<double> t, s;
        for (int r = 0; r < 30; ++r) { auto a = clk::now(); f(); sync(); t.push_back(us(a)); }
        for (int r = 0; r < 5; ++r) { auto a = clk::now(); for (int i = 0; i < 20; ++i) f(); sync(); s.push_back(us(a) / 20); }
        std::sort(t.begin(), t.end()); std::sort(s.begin(), s.end());
        std::printf("%s\t%.1f\t%.1f\n", name, t[15], s[2]);
    } catch (const std::exception& e) { std::printf("%s\terror\terror\t%s\n", name, std::string(e.what()).substr(0, 60).c_str()); }
}
int main(int argc, char** argv) {
    if (argc < 2 || !pick(argv[1])) { std::printf("no device\n"); return 1; }
    for (int64_t n : {int64_t(4096), int64_t(1) << 20, int64_t(1) << 24}) {
        T x = input({n}, 1, 1), y = input({n}, 2, 1);
        run(("dot " + std::to_string(n)).c_str(), [&] { dt(x, y); });
    }
    for (int64_t n : {64, 256, 1024, 2048}) {
        T a = input({n, n}, 3, 1), b = input({n, n}, 4, 1);
        run(("matmul " + std::to_string(n)).c_str(), [&] { mm(a, b); });
    }
    T a = input({1024, 1024}, 5, 1), b = input({1024, 1024}, 6, 1), c = input({1024, 1024}, 7, 1);
    run("gemm_trans_b 1024", [&] { gtb(a, b); });
    run("gemm_alpha_beta 1024", [&] { gab(a, b, c); });
    T p0 = input({1024, 1024}, 8, 1.0f / 16);
    run("matrix_power A^8 1024", [&] { T p = p0; for (int i = 0; i < 7; ++i) p = mm(p, p0); });
    std::vector<T> q, k, v;
    for (int h = 0; h < 8; ++h) { q.push_back(input({1024, 64}, 10 + h, 1)); k.push_back(input({1024, 64}, 20 + h, 1)); v.push_back(input({1024, 64}, 30 + h, 1.0f / 1024)); }
    run("attention 8 heads", [&] { for (int h = 0; h < 8; ++h) { T s = gtb(q[h], k[h]); mm(s, v[h]); } });
}
