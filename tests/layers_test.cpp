// Optimizers, recurrent cells, attention, einsum and pairwise distances against direct references, on every
// device. Public header only.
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

static bool close(const std::vector<float>& got, const std::vector<float>& want, double tolerance = 1e-5) {
    bool ok = got.size() == want.size();
    for (size_t i = 0; ok && i < got.size(); ++i) {
        if (!(std::abs(got[i] - want[i]) <= tolerance * (1 + std::abs(want[i])))) {
            std::fprintf(stderr, "  [%zu] = %.8g, want %.8g\n", i, got[i], want[i]);
            ok = false;
        }
    }
    return ok;
}

static uint32_t rng_state = 31;
static std::vector<float> values(int64_t n) {
    std::vector<float> v(static_cast<size_t>(n));
    for (float& x : v) {
        rng_state = rng_state * 1664525u + 1013904223u;
        x = -1 + 2 * float(rng_state >> 8) / float(1u << 24);
    }
    return v;
}

static void check_device(mf::Device device) {
    const auto on = [&](const std::vector<float>& v, mf::Shape s) { return mf::to(mf::tensor(v, s), device); };
    const auto host = [](const Tensor& t) { return mf::to_vector(mf::to(t, mf::cpu())); };

    // sgd with momentum and weight decay, two steps by hand
    Tensor p = on({1, -2}, {2}), buffer;
    const Tensor g = on({0.5f, 0.5f}, {2});
    mf::sgd(p, g, 0.1f, 0.9f, 0.1f, &buffer);
    mf::sgd(p, g, 0.1f, 0.9f, 0.1f, &buffer);
    // step 1: g' = (0.6, 0.3), p = (0.94, -2.03); step 2: g' = (0.594, 0.297), buf = (1.134, 0.567)
    CHECK(close(host(p), {0.94f - 0.1134f, -2.03f - 0.0567f}));
    // adam: the first step moves every parameter by lr (times the sign of its gradient)
    Tensor a = on({1, 2, 3}, {3}), m = on({0, 0, 0}, {3}), v = on({0, 0, 0}, {3});
    mf::adam(a, on({0.3f, -5, 0.01f}, {3}), m, v, 0.01f, 1);
    CHECK(close(host(a), {0.99f, 2.01f, 2.99f}, 1e-4));
    Tensor b = on({1, 2}, {2}), mb = on({0, 0}, {2}), vb = on({0, 0}, {2});
    mf::adamw(b, on({1, 1}, {2}), mb, vb, 0.1f, 1, 0.9f, 0.999f, 1e-8f, 0.5f);
    CHECK(close(host(b), {0.95f * 1 - 0.1f, 0.95f * 2 - 0.1f}, 1e-4));
    std::vector<Tensor> grads = {on({3, 0}, {2}), on({0, 4}, {2})};
    CHECK(std::abs(mf::clip_grad_norm(grads, 1) - 5) < 1e-5f);
    CHECK(close(host(grads[0]), {0.6f, 0}, 1e-4) && close(host(grads[1]), {0, 0.8f}, 1e-4));

    // lstm and gru cells against the formulas, one sample
    const int64_t in = 3, hid = 2;
    const std::vector<float> xv = values(in), hv = values(hid), cv = values(hid);
    const std::vector<float> wih = values(4 * hid * in), whh = values(4 * hid * hid), bih = values(4 * hid), bhh = values(4 * hid);
    const auto gate = [&](int64_t row) { // (W_ih x + b_ih + W_hh h + b_hh)[row]
        double s = bih[size_t(row)] + bhh[size_t(row)];
        for (int64_t j = 0; j < in; ++j) s += double(wih[size_t(row * in + j)]) * xv[size_t(j)];
        for (int64_t j = 0; j < hid; ++j) s += double(whh[size_t(row * hid + j)]) * hv[size_t(j)];
        return s;
    };
    const auto sig = [](double z) { return 1 / (1 + std::exp(-z)); };
    std::vector<float> want_h, want_c;
    for (int64_t u = 0; u < hid; ++u) {
        const double c = sig(gate(hid + u)) * cv[size_t(u)] + sig(gate(u)) * std::tanh(gate(2 * hid + u));
        want_c.push_back(float(c));
        want_h.push_back(float(sig(gate(3 * hid + u)) * std::tanh(c)));
    }
    const Tensor bi = on(bih, {4 * hid}), bh = on(bhh, {4 * hid});
    const mf::LstmState next = mf::lstm_cell(on(xv, {1, in}), on(hv, {1, hid}), on(cv, {1, hid}), on(wih, {4 * hid, in}),
                                             on(whh, {4 * hid, hid}), &bi, &bh);
    CHECK(close(host(next.h), want_h, 1e-5) && close(host(next.c), want_c, 1e-5));
    {
        const std::vector<float> wi(wih.begin(), wih.begin() + 3 * hid * in), wh(whh.begin(), whh.begin() + 3 * hid * hid);
        const auto gi = [&](int64_t row) {
            double s = 0;
            for (int64_t j = 0; j < in; ++j) s += double(wi[size_t(row * in + j)]) * xv[size_t(j)];
            return s;
        };
        const auto gh = [&](int64_t row) {
            double s = 0;
            for (int64_t j = 0; j < hid; ++j) s += double(wh[size_t(row * hid + j)]) * hv[size_t(j)];
            return s;
        };
        std::vector<float> want;
        for (int64_t u = 0; u < hid; ++u) {
            const double r = sig(gi(u) + gh(u)), z = sig(gi(hid + u) + gh(hid + u));
            const double n = std::tanh(gi(2 * hid + u) + r * gh(2 * hid + u));
            want.push_back(float((1 - z) * n + z * hv[size_t(u)]));
        }
        CHECK(close(host(mf::gru_cell(on(xv, {1, in}), on(hv, {1, hid}), on(wi, {3 * hid, in}), on(wh, {3 * hid, hid}))), want));
    }

    // attention against softmax(q kᵀ / sqrt(d)) v, with the causal mask
    const int64_t heads = 2, l = 3, d = 4;
    const std::vector<float> qv = values(heads * l * d), kv = values(heads * l * d), vv = values(heads * l * d);
    std::vector<float> want;
    for (int64_t hd = 0; hd < heads; ++hd) {
        for (int64_t i = 0; i < l; ++i) {
            std::vector<double> w(static_cast<size_t>(l));
            double total = 0;
            for (int64_t j = 0; j <= i; ++j) {
                double s = 0;
                for (int64_t t = 0; t < d; ++t) s += double(qv[size_t((hd * l + i) * d + t)]) * kv[size_t((hd * l + j) * d + t)];
                w[size_t(j)] = std::exp(s / 2);
                total += w[size_t(j)];
            }
            for (int64_t t = 0; t < d; ++t) {
                double o = 0;
                for (int64_t j = 0; j <= i; ++j) o += w[size_t(j)] / total * vv[size_t((hd * l + j) * d + t)];
                want.push_back(float(o));
            }
        }
    }
    const Tensor att = mf::attention(on(qv, {1, heads, l, d}), on(kv, {1, heads, l, d}), on(vv, {1, heads, l, d}), nullptr, true);
    CHECK(att.shape == (mf::Shape{1, heads, l, d}) && close(host(att), want, 1e-5));

    // einsum
    const Tensor x = on({1, 2, 3, 4, 5, 6}, {2, 3}), y = on({1, 0, 2, 1, 0, 3}, {3, 2});
    CHECK(close(host(mf::einsum("ij,jk->ik", {x, y})), host(mf::matmul(x, y))));
    CHECK(close(host(mf::einsum("ij,jk", {x, y})), host(mf::matmul(x, y))));
    CHECK(close(host(mf::einsum("ij->ji", {x})), {1, 4, 2, 5, 3, 6}));
    CHECK(close(host(mf::einsum("ij->", {x})), {21}));
    CHECK(close(host(mf::einsum("ii->i", {on({1, 2, 3, 4}, {2, 2})})), {1, 4}));
    CHECK(close(host(mf::einsum("ij,ij->i", {x, x})), {14, 77}));
    CHECK(close(host(mf::einsum("i,j->ij", {on({1, 2}, {2}), on({3, 4, 5}, {3})})), {3, 4, 5, 6, 8, 10}));
    CHECK(close(host(mf::einsum("ij,jk,kl->il", {x, y, on({1, 1, 0, 2}, {2, 2})})),
                host(mf::matmul(mf::matmul(x, y), on({1, 1, 0, 2}, {2, 2})))));
    const Tensor bq = on(values(2 * 3 * 4), {2, 3, 4}), bk = on(values(2 * 4 * 5), {2, 4, 5});
    CHECK(close(host(mf::einsum("bij,bjk->bik", {bq, bk})), host(mf::gemm_strided_batched(bq, bk)), 1e-5));

    // pairwise distances
    CHECK(close(host(mf::pairwise_squared_distances(on({0, 0, 1, 1}, {2, 2}), on({1, 0, 3, 4, 0, 0}, {3, 2}))),
                {1, 25, 0, 1, 13, 2}, 1e-5));
}

int main() {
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
        std::printf("layers: all checks passed on %d devices\n", devices);
    }
    return failures == 0 ? 0 : 1;
}
