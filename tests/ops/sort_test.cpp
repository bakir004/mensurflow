// sort and argsort against std::stable_sort (tests/reference/sort.hpp): every axis, both
// directions, many ties, NaN, signed zeros and infinities, short lines (insertion and std::sort
// paths) and long ones (radix, parallel radix), sequential versus parallel kernels, the gradient
// and autograd, views and errors.
#include "backends/cpu/ops/reduction/sort.hpp"
#include "backends/cpu/threads.hpp"
#include "gradient_check.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/sort.hpp"
#include "test_util.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mensurflow;

namespace {

const float nan = std::numeric_limits<float>::quiet_NaN();
const float inf = std::numeric_limits<float>::infinity();

// Values with many ties, signed zeros, infinities and NaNs.
std::vector<float> tricky_values(std::int64_t n, std::uint32_t seed) {
    auto v = test::random_values(n, seed, -4.0f, 4.0f);
    for (std::size_t k = 0; k < v.size(); ++k) {
        switch (k % 11) {
        case 0:
            v[k] = std::round(v[k]); // ties
            break;
        case 3:
            v[k] = -0.0f;
            break;
        case 4:
            v[k] = 0.0f;
            break;
        case 6:
            v[k] = (k % 2) != 0 ? inf : -inf;
            break;
        case 8:
            v[k] = nan;
            break;
        default:
            break;
        }
    }
    return v;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void check(const Shape& shape, int axis, bool descending, std::uint32_t seed) {
    const auto x = tricky_values(numel(shape), seed);
    std::int64_t outer = 1, inner = 1;
    for (int k = 0; k < axis; ++k) {
        outer *= shape[static_cast<std::size_t>(k)];
    }
    for (std::size_t k = static_cast<std::size_t>(axis) + 1; k < shape.size(); ++k) {
        inner *= shape[k];
    }
    const auto want =
        reference::sort(x, outer, shape[static_cast<std::size_t>(axis)], inner, descending);
    const std::string label = "sort " + to_string(shape) + " axis " + std::to_string(axis) +
                              (descending ? " descending" : "");
    const SortResult got = sort(Tensor::from_vector(x, shape), axis, descending);
    test::require(got.values.shape() == shape && got.indices.dtype() == DType::I64,
                  label + ": shapes");
    test::require(got.indices.to_vector<std::int64_t>() == want.indices, label + ": indices");
    test::require(same_bits(got.values.to_vector<float>(), want.values), label + ": values");
    test::require(argsort(Tensor::from_vector(x, shape), axis, descending)
                          .to_vector<std::int64_t>() == want.indices,
                  label + ": argsort");
}

void test_against_reference() {
    std::uint32_t seed = 1;
    for (const Shape& shape : std::vector<Shape>{{1}, {7}, {33}, {100}, {5, 3}, {3, 40},
                                                  {2, 3, 4}, {4, 2500}, {3, 2049, 2}, {6000}}) {
        for (int axis = 0; axis < static_cast<int>(shape.size()); ++axis) {
            for (bool descending : {false, true}) {
                check(shape, axis, descending, seed++);
            }
        }
    }
}

// The kernels directly: the parallel radix sort of long lines and the line-parallel path.
void test_parallel() {
    const int original = cpu::max_threads();
    struct Case {
        std::int64_t outer, width, inner;
    };
    for (const Case& c : std::vector<Case>{{1, 300000, 1}, {2, 200000, 1}, {1, 140000, 3},
                                          {500, 3000, 1}, {64, 64, 4}}) {
        const std::int64_t n = c.outer * c.width * c.inner;
        auto x = tricky_values(n, 9);
        // Few distinct keys in a long line: the radix sort must keep their input order.
        for (std::size_t k = 0; k < x.size(); k += 5) {
            x[k] = 1.5f;
        }
        const cpu::AxisDims d{c.outer, c.width, c.inner};
        for (bool descending : {false, true}) {
            const auto want = reference::sort(x, c.outer, c.width, c.inner, descending);
            std::vector<float> values(x.size());
            std::vector<std::int64_t> indices(x.size());
            cpu::set_max_threads(1);
            cpu::sort_f32_sequential(x.data(), values.data(), indices.data(), d, descending);
            const std::string label = "kernel " + std::to_string(c.outer) + "x" +
                                      std::to_string(c.width) + "x" + std::to_string(c.inner);
            test::require(indices == want.indices && same_bits(values, want.values),
                          label + ": sequential");
            for (int threads : {2, 5, 12, 24}) {
                cpu::set_max_threads(threads);
                std::fill(indices.begin(), indices.end(), -1);
                cpu::sort_f32_parallel(x.data(), values.data(), indices.data(), d, descending);
                test::require(indices == want.indices && same_bits(values, want.values),
                              label + ": parallel at " + std::to_string(threads) + " threads");
            }
        }
    }
    cpu::set_max_threads(original);
}

void test_gradient() {
    const Shape shape{3, 5, 2};
    const auto x = test::random_values(30, 4);
    const auto w = test::random_values(30, 5);
    for (int axis = 0; axis < 3; ++axis) {
        for (bool descending : {false, true}) {
            Tensor leaf = Tensor::from_vector(x, shape);
            leaf.set_requires_grad();
            const SortResult r = sort(leaf, axis, descending);
            test::weighted_loss(r.values, w).backward();
            const auto numeric = test::numeric_gradient(
                [&](const std::vector<float>& v) {
                    return sort(Tensor::from_vector(v, shape), axis, descending)
                        .values.to_vector<float>();
                },
                x, w, 1e-3f);
            test::require_close(leaf.grad().to_vector<float>(), numeric, 1e-3, 1e-3,
                                "sort gradient axis " + std::to_string(axis));
            // sort_backward directly: a scatter through the indices.
            test::require_close(
                sort_backward(Tensor::from_vector(w, shape), r.indices, axis).to_vector<float>(),
                leaf.grad().to_vector<float>(), 0, 0, "sort_backward");
        }
    }
}

void test_views_and_errors() {
    const auto x = test::random_values(20, 8);
    const Tensor view = Tensor::from_vector(x, {4, 5}).transpose(0, 1);
    test::require(sort(view, 1).indices.to_vector<std::int64_t>() ==
                      sort(view.contiguous(), 1).indices.to_vector<std::int64_t>(),
                  "sort of a view");
    test::require(sort(Tensor::empty({3, 0}), 1).values.shape() == (Shape{3, 0}), "empty axis");
    test::require(sort(Tensor::empty({0, 4}), 1).values.numel() == 0, "no lines");

    using E = std::invalid_argument;
    test::require_throws<E>([] { sort(Tensor::ones({})); }, "sort of a scalar");
    test::require_throws<E>([] { sort(Tensor::ones({2, 2}), 2); }, "axis out of range");
    test::require_throws<E>([] { argsort(Tensor::zeros({3}, DType::I64)); }, "I64 input");
    test::require_throws<E>(
        [] { sort_backward(Tensor::ones({3}), Tensor::zeros({4}, DType::I64)); },
        "indices of another shape");
}

} // namespace

int main() {
    return test::run("sort_test", [] {
        test_against_reference();
        test_parallel();
        test_gradient();
        test_views_and_errors();
    });
}
