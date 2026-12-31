// The indexing ops against hand-written results (PyTorch's and TensorFlow's documented examples where
// there is one). The view scatters also on every GPU. Public header only.
#include <mensurflow.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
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

template <class F>
static bool throws(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

using F = std::vector<float>;
using I = std::vector<int64_t>;

static void check_cpu() {
    CHECK((mf::to_vector(mf::arange(1, 2, 0.25)) == F{1, 1.25f, 1.5f, 1.75f}));
    CHECK((mf::to_ints(mf::arange(5, 0, -2, mf::DType::i64)) == I{5, 3, 1}));
    CHECK(mf::arange(3).shape == (mf::Shape{3}) && mf::arange(0, -1).shape == (mf::Shape{0}));

    CHECK((mf::to_ints(mf::one_hot(mf::int_tensor({2, 0}, {2}), 3)) == I{0, 0, 1, 1, 0, 0}));
    const Tensor w = mf::tensor({0, 1, 10, 11, 20, 21}, {3, 2});
    const Tensor e = mf::embedding(w, mf::int_tensor({2, 0, 1, 2}, {2, 2}));
    CHECK(e.shape == (mf::Shape{2, 2, 2}) && (mf::to_vector(e) == F{20, 21, 0, 1, 10, 11, 20, 21}));
    CHECK((mf::to_vector(mf::hardmax(mf::tensor({1, 3, 3, 5, 2, 0}, {2, 3}))) == F{0, 1, 0, 1, 0, 0}));
    CHECK((mf::to_vector(mf::hardmax(mf::tensor({1, 3, 3, 5, 2, 0}, {2, 3}), 0)) == F{0, 1, 1, 1, 0, 0}));

    // torch.scatter's example: src [[1..5],[6..10]], index [[0, 1, 2, 0]] along 0 into zeros(3, 5)
    const Tensor src = mf::tensor({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, {2, 5});
    const Tensor z = mf::zeros({3, 5});
    CHECK((mf::to_vector(mf::scatter(z, 0, mf::int_tensor({0, 1, 2, 0}, {1, 4}), src)) ==
           F{1, 0, 0, 4, 0, 0, 2, 0, 0, 0, 0, 0, 3, 0, 0}));
    CHECK((mf::to_vector(mf::scatter(mf::zeros({2, 4}), 1, mf::int_tensor({1, 3}, {2, 1}), 7.0f)) == F{0, 7, 0, 0, 0, 0, 0, 7}));
    const Tensor base = mf::tensor({1, 2, 3, 4}, {4});
    const Tensor to = mf::int_tensor({0, 1, 0, 1, 2, 1}, {6});
    const Tensor v = mf::tensor({1, 2, 3, 4, 5, 6}, {6});
    CHECK((mf::to_vector(mf::scatter_reduce(base, 0, to, v, mf::ScatterReduction::sum)) == F{5, 14, 8, 4}));
    CHECK((mf::to_vector(mf::scatter_reduce(base, 0, to, v, mf::ScatterReduction::sum, false)) == F{4, 12, 5, 4}));
    CHECK((mf::to_vector(mf::scatter_reduce(base, 0, to, v, mf::ScatterReduction::amax)) == F{3, 6, 5, 4}));
    CHECK((mf::to_vector(mf::scatter_reduce(base, 0, to, v, mf::ScatterReduction::mean)) == F{5.0f / 3, 14.0f / 4, 4, 4}));
    CHECK((mf::to_vector(mf::scatter_reduce(base, 0, to, v, mf::ScatterReduction::prod, false)) == F{3, 48, 5, 4}));

    const Tensor m = mf::zeros({3, 2});
    CHECK((mf::to_vector(mf::index_put(m, {mf::int_tensor({0, 2}, {2})}, mf::tensor({5}, {1}))) == F{5, 5, 0, 0, 5, 5}));
    CHECK((mf::to_vector(mf::index_put(m, {mf::int_tensor({1, 1}, {2}), mf::int_tensor({0, -1}, {2})},
                                       mf::tensor({1, 2}, {2}))) == F{0, 0, 1, 2, 0, 0}));
    CHECK((mf::to_vector(mf::index_put(m, {mf::int_tensor({1, 1}, {2}), mf::int_tensor({0, 0}, {2})},
                                       mf::tensor({1, 2}, {2}), true)) == F{0, 0, 3, 0, 0, 0}));

    const Tensor x = mf::tensor({1, 2, 3, 4, 5, 6}, {2, 3});
    const Tensor mask = mf::bool_tensor({true, false, true}, {3});
    CHECK((mf::to_vector(mf::masked_select(x, mask)) == F{1, 3, 4, 6}));
    CHECK((mf::to_vector(mf::masked_scatter(x, mask, mf::tensor({9, 8, 7, 6, 5}, {5}))) == F{9, 2, 8, 7, 5, 6}));
    CHECK((mf::to_ints(mf::nonzero(mf::tensor({0, 1, 0, 2}, {2, 2}))) == I{0, 1, 1, 1}));
    CHECK(mf::nonzero(mf::zeros({2, 2})).shape == (mf::Shape{0, 2}));

    // TensorFlow's gather_nd examples
    const Tensor g = mf::tensor({1, 2, 3, 4}, {2, 2});
    CHECK((mf::to_vector(mf::gather_nd(g, mf::int_tensor({0, 0, 1, 1}, {2, 2}))) == F{1, 4}));
    CHECK((mf::to_vector(mf::gather_nd(g, mf::int_tensor({1, 0}, {2, 1}))) == F{3, 4, 1, 2}));
    const Tensor b = mf::tensor({1, 2, 3, 4, 5, 6, 7, 8}, {2, 2, 2});
    CHECK((mf::to_vector(mf::gather_nd(b, mf::int_tensor({1, 0}, {2, 1}), 1)) == F{3, 4, 5, 6}));
    CHECK((mf::to_vector(mf::scatter_nd(mf::int_tensor({4, 3, 1, 7}, {4, 1}), mf::tensor({9, 10, 11, 12}, {4}), {8})) ==
           F{0, 11, 0, 10, 9, 0, 0, 12}));
    CHECK((mf::to_vector(mf::scatter_nd(g, mf::int_tensor({1, 1}, {2, 1}), mf::tensor({1, 1, 2, 2}, {2, 2}), true)) ==
           F{1, 2, 6, 7}));

    const mf::UniqueResult u = mf::unique(mf::tensor({3, 1, 3, 2, 1, 3}, {2, 3}));
    CHECK((mf::to_vector(u.values) == F{1, 2, 3}));
    CHECK((mf::to_ints(u.inverse) == I{2, 0, 2, 1, 0, 2}) && u.inverse.shape == (mf::Shape{2, 3}));
    CHECK((mf::to_ints(u.counts) == I{2, 1, 3}));
    CHECK((mf::to_ints(mf::unique(mf::int_tensor({int64_t(1) << 60, 5, int64_t(1) << 60}, {3})).values) ==
           I{5, int64_t(1) << 60}));

    CHECK(throws([&] { mf::one_hot(mf::int_tensor({3}, {1}), 3); }));
    CHECK(throws([&] { mf::embedding(w, mf::int_tensor({-1}, {1})); }));
    CHECK(throws([&] { mf::scatter(z, 0, mf::int_tensor({3}, {1, 1}), src); }));
    CHECK(throws([&] { mf::scatter(z, 0, mf::tensor({0}, {1, 1}), src); }));
    CHECK(throws([&] { mf::masked_scatter(x, mask, mf::tensor({1}, {1})); }));
    CHECK(throws([&] { mf::gather_nd(g, mf::int_tensor({0, 0, 0}, {1, 3})); }));
    CHECK(throws([&] { mf::arange(0, 1, 0); }));
}

static void check_view_scatters(mf::Device device) {
    const Tensor x = mf::to(mf::zeros({3, 3}), device);
    const auto host = [](const Tensor& t) { return mf::to_vector(mf::to(t, mf::cpu())); };
    CHECK((host(mf::slice_scatter(x, mf::to(mf::ones({3, 1}), device), 1, 2)) == F{0, 0, 1, 0, 0, 1, 0, 0, 1}));
    CHECK((host(mf::select_scatter(x, mf::to(mf::tensor({1, 2, 3}, {3}), device), 0, -1)) == F{0, 0, 0, 0, 0, 0, 1, 2, 3}));
    CHECK((host(mf::diagonal_scatter(x, mf::to(mf::tensor({7, 8}, {2}), device), 1)) == F{0, 7, 0, 0, 0, 8, 0, 0, 0}));
    CHECK(host(x) == F(9, 0)); // x itself is unchanged
    CHECK(throws([&] { mf::slice_scatter(x, mf::to(mf::ones({3, 2}), device), 1, 2); }));
}

int main() {
    check_cpu();
    int devices = 0;
    for (mf::Device device : mf::list_devices()) {
        try {
            check_view_scatters(device);
            ++devices;
        } catch (const std::runtime_error& e) {
            std::fprintf(stderr, "skipping %s: %s\n", mf::name(device).c_str(), e.what());
        }
    }
    if (failures == 0) {
        std::printf("indexing: all checks passed (view scatters on %d devices)\n", devices);
    }
    return failures == 0 ? 0 : 1;
}
