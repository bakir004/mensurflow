// Convolutions, pooling and upsampling against naive loops, on every device. conv_transpose2d is checked
// against its definition (each input pixel scatters the kernel into the output), not against conv2d.
#include <mensurflow.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace mf = mensurflow;
using mf::Tensor;

static int failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition);     \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

static uint32_t rng_state = 4242;
static std::vector<float> values(int64_t n) {
    std::vector<float> v(static_cast<size_t>(n));
    for (float& x : v) {
        rng_state = rng_state * 1664525u + 1013904223u;
        x = -1 + 2 * float(rng_state >> 8) / float(1u << 24);
    }
    return v;
}

static bool close(const std::vector<float>& got, const std::vector<double>& want, const char* what, const std::string& where) {
    bool ok = got.size() == want.size();
    for (size_t i = 0; ok && i < got.size(); ++i) {
        if (!(std::abs(got[i] - want[i]) <= 1e-4 * (1 + std::abs(want[i])))) {
            std::fprintf(stderr, "%s on %s: [%zu] = %.7g, want %.7g\n", what, where.c_str(), i, got[i], want[i]);
            ok = false;
        }
    }
    if (got.size() != want.size()) {
        std::fprintf(stderr, "%s on %s: %zu values, want %zu\n", what, where.c_str(), got.size(), want.size());
    }
    return ok;
}

struct Conv {
    int64_t n, c, h, w, o, kh, kw, sh, sw, ph, pw, dh, dw, groups;
};

static std::vector<double> conv_reference(const Conv& p, const std::vector<float>& x, const std::vector<float>& wt,
                                          const std::vector<float>& b, int64_t& ho, int64_t& wo) {
    ho = (p.h + 2 * p.ph - p.dh * (p.kh - 1) - 1) / p.sh + 1;
    wo = (p.w + 2 * p.pw - p.dw * (p.kw - 1) - 1) / p.sw + 1;
    const int64_t cg = p.c / p.groups, og = p.o / p.groups;
    std::vector<double> y(size_t(p.n * p.o * ho * wo));
    for (int64_t n = 0; n < p.n; ++n)
        for (int64_t o = 0; o < p.o; ++o)
            for (int64_t i = 0; i < ho; ++i)
                for (int64_t j = 0; j < wo; ++j) {
                    double s = b.empty() ? 0 : b[size_t(o)];
                    const int64_t g = o / og;
                    for (int64_t c = 0; c < cg; ++c)
                        for (int64_t u = 0; u < p.kh; ++u)
                            for (int64_t v = 0; v < p.kw; ++v) {
                                const int64_t r = i * p.sh - p.ph + u * p.dh, q = j * p.sw - p.pw + v * p.dw;
                                if (r >= 0 && r < p.h && q >= 0 && q < p.w) {
                                    s += double(x[size_t(((n * p.c + g * cg + c) * p.h + r) * p.w + q)]) *
                                         wt[size_t(((o * cg + c) * p.kh + u) * p.kw + v)];
                                }
                            }
                    y[size_t(((n * p.o + o) * ho + i) * wo + j)] = s;
                }
    return y;
}

static void check_device(mf::Device device) {
    const std::string where = mf::name(device);
    const auto on = [&](const std::vector<float>& v, mf::Shape s) { return mf::to(mf::tensor(v, s), device); };
    const auto host = [](const Tensor& t) { return mf::to_vector(mf::to(t, mf::cpu())); };
    for (const Conv& p : {Conv{2, 3, 9, 8, 4, 3, 3, 1, 1, 1, 1, 1, 1, 1}, Conv{1, 4, 11, 10, 6, 3, 2, 2, 3, 1, 0, 2, 1, 2},
                          Conv{2, 2, 5, 5, 2, 1, 1, 1, 1, 0, 0, 1, 1, 2}}) {
        const std::vector<float> x = values(p.n * p.c * p.h * p.w), w = values(p.o * (p.c / p.groups) * p.kh * p.kw),
                                 b = values(p.o);
        int64_t ho = 0, wo = 0;
        const std::vector<double> want = conv_reference(p, x, w, b, ho, wo);
        const Tensor bias = on(b, {p.o});
        const Tensor y = mf::conv2d(on(x, {p.n, p.c, p.h, p.w}), on(w, {p.o, p.c / p.groups, p.kh, p.kw}), &bias,
                                    {p.sh, p.sw}, {p.ph, p.pw}, {p.dh, p.dw}, p.groups);
        CHECK(y.shape == (mf::Shape{p.n, p.o, ho, wo}));
        CHECK(close(host(y), want, "conv2d", where));
    }
    // conv1d is conv2d with height 1
    const std::vector<float> x1 = values(2 * 3 * 7), w1 = values(4 * 3 * 3);
    int64_t ho = 0, wo = 0;
    CHECK(close(host(mf::conv1d(on(x1, {2, 3, 7}), on(w1, {4, 3, 3}), nullptr, 2, 1)),
                conv_reference({2, 3, 1, 7, 4, 1, 3, 1, 2, 0, 1, 1, 1, 1}, x1, w1, {}, ho, wo), "conv1d", where));

    // conv_transpose2d by its definition: y[n][g*og + o][i*s - p + u*d][j*s - p + v*d] += x[n][c][i][j] w[c][o][u][v]
    {
        const int64_t n = 1, c = 4, h = 3, w = 4, og = 3, groups = 2, kh = 3, kw = 2, s = 2, pd = 1, op = 1, dl = 1;
        const std::vector<float> xv = values(n * c * h * w), wv = values(c * og * kh * kw);
        const int64_t ho2 = (h - 1) * s - 2 * pd + dl * (kh - 1) + op + 1, wo2 = (w - 1) * s - 2 * pd + dl * (kw - 1) + op + 1;
        std::vector<double> want(size_t(n * og * groups * ho2 * wo2), 0);
        for (int64_t ci = 0; ci < c; ++ci)
            for (int64_t i = 0; i < h; ++i)
                for (int64_t j = 0; j < w; ++j)
                    for (int64_t o = 0; o < og; ++o)
                        for (int64_t u = 0; u < kh; ++u)
                            for (int64_t v = 0; v < kw; ++v) {
                                const int64_t r = i * s - pd + u * dl, q = j * s - pd + v * dl;
                                const int64_t oc = (ci / (c / groups)) * og + o;
                                if (r >= 0 && r < ho2 && q >= 0 && q < wo2) {
                                    want[size_t((oc * ho2 + r) * wo2 + q)] +=
                                        double(xv[size_t((ci * h + i) * w + j)]) * wv[size_t(((ci * og + o) * kh + u) * kw + v)];
                                }
                            }
        const Tensor y = mf::conv_transpose2d(on(xv, {n, c, h, w}), on(wv, {c, og, kh, kw}), nullptr, {s, s}, {pd, pd},
                                              {op, op}, {dl, dl}, groups);
        CHECK(y.shape == (mf::Shape{n, og * groups, ho2, wo2}));
        CHECK(close(host(y), want, "conv_transpose2d", where));
    }

    // pooling on a 4 x 4 image
    const Tensor img = on({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, {1, 1, 4, 4});
    CHECK((host(mf::max_pool2d(img, {2, 2})) == std::vector<float>{6, 8, 14, 16}));
    CHECK((host(mf::max_pool2d(img, {3, 3}, {2, 2}, {1, 1})) == std::vector<float>{6, 8, 14, 16}));
    CHECK((host(mf::avg_pool2d(img, {2, 2})) == std::vector<float>{3.5f, 5.5f, 11.5f, 13.5f}));
    CHECK(close(host(mf::avg_pool2d(img, {2, 2}, {2, 2}, {1, 1})), {0.25, 1.25, 1, 3.5, 8.5, 5, 3.25, 7.25, 4}, "avg pad", where));
    CHECK(close(host(mf::avg_pool2d(img, {2, 2}, {2, 2}, {1, 1}, false)), {1, 2.5, 4, 7, 8.5, 10, 13, 14.5, 16}, "avg nopad", where));
    CHECK(close(host(mf::adaptive_avg_pool2d(img, {3, 2})), {3.5, 5.5, 7.5, 9.5, 11.5, 13.5}, "adaptive", where));
    CHECK((host(mf::global_avg_pool2d(img)) == std::vector<float>{8.5f}));
    CHECK((host(mf::global_max_pool2d(img)) == std::vector<float>{16}));
    const Tensor small = on({1, 2, 3, 4}, {1, 1, 2, 2});
    CHECK((host(mf::upsample_nearest2d(small, {4, 4})) == std::vector<float>{1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4}));
}

static void check_cpu_only() {
    const Tensor img = mf::tensor({1, 9, 3, 4, 5, 6, 7, 8, 9}, {1, 1, 3, 3});
    const mf::MaxPool2dResult r = mf::max_pool2d_with_indices(img, {2, 2}, {1, 1});
    CHECK((mf::to_vector(r.output) == std::vector<float>{9, 9, 8, 9}));
    CHECK((mf::to_ints(r.indices) == std::vector<int64_t>{1, 1, 7, 8}));
    CHECK((mf::to_vector(mf::upsample_nearest2d(mf::tensor({1, 2, 3}, {1, 1, 1, 3}), {1, 5})) ==
           std::vector<float>{1, 1, 2, 2, 3}));
    // torch.nn.functional.interpolate([[1, 2], [3, 4]], size 4, bilinear): align_corners False / True
    const Tensor s = mf::tensor({1, 2, 3, 4}, {1, 1, 2, 2});
    const std::vector<float> half = mf::to_vector(mf::upsample_bilinear2d(s, {4, 4}));
    CHECK(close({half[0], half[1], half[2], half[5]}, {1, 1.25, 1.75, 1.75}, "bilinear", "cpu"));
    const std::vector<float> corners = mf::to_vector(mf::upsample_bilinear2d(s, {3, 3}, true));
    CHECK(close(corners, {1, 1.5, 2, 2, 2.5, 3, 3, 3.5, 4}, "bilinear corners", "cpu"));
}

int main() {
    check_cpu_only();
    int devices = 0;
    for (mf::Device device : mf::list_devices()) {
        try {
            check_device(device);
            ++devices;
        } catch (const std::runtime_error& e) {
            std::fprintf(stderr, "skipping %s: %s\n", mf::name(device).c_str(), e.what());
        }
    }
    if (failures == 0) {
        std::printf("conv: all checks passed on %d devices\n", devices);
    }
    return failures == 0 ? 0 : 1;
}
