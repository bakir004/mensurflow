// Sorting, search, segment reductions and the random tensors. CPU. Public header only.
#include <mensurflow.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace mf = mensurflow;
using mf::Tensor;
using F = std::vector<float>;
using I = std::vector<int64_t>;

static int failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition);     \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

template <class Fn>
static bool throws(Fn f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

int main() {
    const Tensor x = mf::tensor({3, NAN, 1, 2, 1, 0}, {2, 3});
    const mf::SortResult s = mf::sort(x, 1);
    const F v = mf::to_vector(s.values);
    CHECK(v[0] == 1 && v[1] == 3 && std::isnan(v[2]) && v[3] == 0 && v[4] == 1 && v[5] == 2);
    CHECK((mf::to_ints(s.indices) == I{2, 0, 1, 2, 1, 0}));
    const F down = mf::to_vector(mf::sort(x, 1, true).values);
    CHECK(std::isnan(down[0]) && down[1] == 3 && down[2] == 1);
    CHECK((mf::to_ints(mf::argsort(mf::tensor({2, 1, 2, 1}, {4}))) == I{1, 3, 0, 2})); // stable
    CHECK((mf::to_ints(mf::argsort(mf::int_tensor({5, 9, 7}, {3}), 0, true)) == I{1, 2, 0}));
    CHECK((mf::to_vector(mf::sort(mf::tensor({4, 3, 2, 1}, {2, 2}), 0).values) == F{2, 1, 4, 3}));

    const Tensor edges = mf::tensor({1, 3, 5, 7, 9}, {5});
    const Tensor q = mf::tensor({3, 6, 9, 0, 10}, {5});
    CHECK((mf::to_ints(mf::searchsorted(edges, q)) == I{1, 3, 4, 0, 5}));
    CHECK((mf::to_ints(mf::searchsorted(edges, q, true)) == I{2, 3, 5, 0, 5}));
    CHECK((mf::to_ints(mf::bucketize(mf::tensor({3, 6, 9}, {3}), edges)) == I{1, 3, 4}));
    const Tensor rows = mf::tensor({1, 3, 5, 7, 9, 2, 4, 6, 8, 10}, {2, 5});
    CHECK((mf::to_ints(mf::searchsorted(rows, mf::tensor({3, 6, 9, 3, 6, 9}, {2, 3}))) == I{1, 3, 4, 1, 2, 4}));

    const Tensor data = mf::tensor({1, 2, 3, 4, 5, 6, 7, 8}, {4, 2});
    CHECK((mf::to_vector(mf::segment_sum(data, mf::int_tensor({0, 0, 1, 3}, {4}))) == F{4, 6, 5, 6, 0, 0, 7, 8}));
    const Tensor ids = mf::int_tensor({1, 0, 1, 1}, {4});
    CHECK((mf::to_vector(mf::unsorted_segment_sum(data, ids, 3)) == F{3, 4, 13, 16, 0, 0}));
    CHECK((mf::to_vector(mf::unsorted_segment_prod(data, ids, 2)) == F{3, 4, 35, 96}));
    CHECK((mf::to_vector(mf::unsorted_segment_max(data, ids, 3)) == F{3, 4, 7, 8, -INFINITY, -INFINITY}));
    CHECK((mf::to_ints(mf::unsorted_segment_min(mf::int_tensor({4, 2, 9}, {3}), mf::int_tensor({0, 0, 1}, {3}), 3)) ==
           I{2, 9, std::numeric_limits<int64_t>::max()}));
    CHECK(throws([&] { mf::segment_sum(data, mf::int_tensor({1, 0, 1, 1}, {4})); }));
    CHECK(throws([&] { mf::unsorted_segment_sum(data, ids, 1); }));

    // random: reproducible per seed, different without one, with the right moments
    CHECK(mf::to_vector(mf::uniform({100}, 0, 1, 7)) == mf::to_vector(mf::uniform({100}, 0, 1, 7)));
    CHECK(mf::to_vector(mf::uniform({100})) != mf::to_vector(mf::uniform({100})));
    const Tensor u = mf::uniform({200000}, -2, 3, 1);
    CHECK(std::abs(mf::item(mf::mean(u)) - 0.5f) < 0.02f && mf::item(mf::min(u)) >= -2 && mf::item(mf::max(u)) < 3);
    const Tensor n = mf::normal({200000}, 1, 2, 2);
    CHECK(std::abs(mf::item(mf::mean(n)) - 1) < 0.02f && std::abs(mf::item(mf::std(n)) - 2) < 0.02f);
    CHECK(std::abs(mf::item(mf::mean(mf::cast(mf::bernoulli({100000}, 0.3f, 3), mf::DType::f32))) - 0.3f) < 0.01f);
    I perm = mf::to_ints(mf::randperm(50, 4));
    std::sort(perm.begin(), perm.end());
    I want(50);
    for (int64_t i = 0; i < 50; ++i) want[size_t(i)] = i;
    CHECK(perm == want);
    const mf::DropoutResult d = mf::dropout(mf::ones({100000}), 0.25f, true, 5);
    CHECK(std::abs(mf::item(mf::mean(d.output)) - 1) < 0.02f && mf::item(mf::max(d.output)) == 1.0f / 0.75f);
    CHECK(mf::dropout(mf::ones({4}), 0.5f, false).output.storage != nullptr);
    const Tensor w = mf::kaiming_uniform({64, 32, 3, 3}, 0, mf::FanMode::fan_in, mf::Nonlinearity::relu, 6);
    CHECK(mf::item(mf::max(mf::abs(w))) <= std::sqrt(2.0f) * std::sqrt(3.0f / (32 * 9)) + 1e-6f);
    CHECK(std::abs(mf::item(mf::std(mf::xavier_normal({256, 512}, 1, 8))) - std::sqrt(2.0f / 768)) < 0.002f);
    CHECK(std::abs(mf::calculate_gain(mf::Nonlinearity::tanh) - 5.0f / 3) < 1e-6f);
    CHECK(throws([&] { mf::xavier_uniform({5}); }));

    if (failures == 0) {
        std::printf("sort and random: all checks passed\n");
    }
    return failures == 0 ? 0 : 1;
}
