// segment_sum and unsorted_segment_sum / _max / _min / _prod against the list-based references in
// tests/reference/segment.hpp: empty segments, ties, zeros in products, NaN, multi-dimensional rows,
// gradients and autograd, sequential versus parallel kernels (exact), and the id checks.
#include "backends/cpu/ops/reduction/segment.hpp"
#include "backends/cpu/threads.hpp"
#include "gradient_check.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/segment.hpp"
#include "test_util.hpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mensurflow;

namespace {

using Op = std::function<Tensor(const Tensor&, const Tensor&, std::int64_t)>;

struct Kind {
    std::string name;
    reference::Segment ref;
    Op op;
};

std::vector<Kind> kinds() {
    return {
        {"sum", reference::Segment::Sum,
         [](const Tensor& d, const Tensor& i, std::int64_t n) {
             return unsorted_segment_sum(d, i, n);
         }},
        {"max", reference::Segment::Max,
         [](const Tensor& d, const Tensor& i, std::int64_t n) {
             return unsorted_segment_max(d, i, n);
         }},
        {"min", reference::Segment::Min,
         [](const Tensor& d, const Tensor& i, std::int64_t n) {
             return unsorted_segment_min(d, i, n);
         }},
        {"prod", reference::Segment::Prod,
         [](const Tensor& d, const Tensor& i, std::int64_t n) {
             return unsorted_segment_prod(d, i, n);
         }},
    };
}

void test_against_reference() {
    const std::vector<std::int64_t> ids{3, 0, 3, 1, 0, 3, 5, 0, 1}; // segments 2 and 4 are empty
    for (const Shape& shape : std::vector<Shape>{{9}, {9, 4}, {9, 2, 3}}) {
        const std::int64_t inner = numel(shape) / 9;
        auto data = test::random_values(numel(shape), 3, -2.0f, 2.0f);
        // Ties for max and min, a zero for prod.
        data[0] = data[static_cast<std::size_t>(2 * inner)] = 5.0f;
        data[static_cast<std::size_t>(inner)] = 0.0f;
        const Tensor td = Tensor::from_vector(data, shape);
        const Tensor ti = Tensor::from_vector(ids, {9});
        for (const Kind& k : kinds()) {
            const std::string label = k.name + " " + to_string(shape);
            const Tensor out = k.op(td, ti, 6);
            Shape want_shape = shape;
            want_shape[0] = 6;
            test::require(out.shape() == want_shape, label + ": shape");
            test::require_close(out.to_vector<float>(),
                                reference::segment_reduce(data, ids, 6, inner, k.ref), 1e-6, 1e-6,
                                label);
            const auto g = test::random_values(out.numel(), 4);
            Tensor leaf = Tensor::from_vector(data, shape);
            leaf.set_requires_grad();
            test::weighted_loss(k.op(leaf, ti, 6), g).backward();
            test::require_close(leaf.grad().to_vector<float>(),
                                reference::segment_reduce_backward(data, ids, 6, inner, k.ref, g),
                                1e-6, 1e-5, label + ": autograd");
        }
    }
}

void test_segment_sum_sorted() {
    const std::vector<std::int64_t> ids{0, 0, 1, 3, 3, 3};
    const auto data = test::random_values(12, 5);
    const Tensor out = segment_sum(Tensor::from_vector(data, {6, 2}), Tensor::from_vector(ids, {6}));
    test::require(out.shape() == (Shape{4, 2}), "segment_sum: segments = last id + 1");
    test::require_close(out.to_vector<float>(),
                        reference::segment_reduce(data, ids, 4, 2, reference::Segment::Sum), 1e-6,
                        1e-6, "segment_sum");
    test::require(segment_sum(Tensor::empty({0, 3}), Tensor::empty({0}, DType::I64)).shape() ==
                      (Shape{0, 3}),
                  "segment_sum of no rows");
    test::require_throws<std::invalid_argument>(
        [&] {
            segment_sum(Tensor::from_vector(data, {6, 2}),
                        Tensor::from_vector(std::vector<std::int64_t>{0, 1, 0, 2, 2, 2}, {6}));
        },
        "unsorted ids in segment_sum");
}

void test_special_values() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const Tensor d = Tensor::from_vector(std::vector<float>{1, nan, 3, 2}, {4});
    const Tensor i = Tensor::from_vector(std::vector<std::int64_t>{0, 0, 1, 1}, {4});
    test::require(std::isnan(unsorted_segment_max(d, i, 3).to_vector<float>()[0]), "max NaN");
    test::require(std::isnan(unsorted_segment_min(d, i, 3).to_vector<float>()[0]), "min NaN");
    const auto mx = unsorted_segment_max(d, i, 3).to_vector<float>();
    const auto mn = unsorted_segment_min(d, i, 3).to_vector<float>();
    test::require(mx[2] == std::numeric_limits<float>::lowest() &&
                      mn[2] == std::numeric_limits<float>::max(),
                  "empty max and min segments");
    test::require(unsorted_segment_prod(d, i, 3).to_vector<float>()[2] == 1.0f,
                  "empty prod segment");
    // Products with two zeros: every gradient in the segment is zero.
    Tensor leaf = Tensor::from_vector(std::vector<float>{0, 2, 0, 5}, {4});
    leaf.set_requires_grad();
    sum(unsorted_segment_prod(leaf, Tensor::zeros({4}, DType::I64), 1)).backward();
    test::require_close(leaf.grad().to_vector<float>(), std::vector<float>{0, 0, 0, 0}, 0, 0,
                        "prod gradient with two zeros");
}

void test_parallel() {
    const int original = cpu::max_threads();
    struct Case {
        std::int64_t rows, inner, segments;
    };
    for (const Case& c : std::vector<Case>{{100000, 1, 37}, {5000, 300, 64}, {20000, 8, 3},
                                          {3000, 16, 5000}, {300000, 4, 8}}) {
        const auto data = test::random_values(c.rows * c.inner, 61);
        std::vector<std::int64_t> ids(static_cast<std::size_t>(c.rows));
        std::uint32_t state = 7;
        for (auto& id : ids) {
            state = state * 1664525u + 1013904223u;
            id = static_cast<std::int64_t>((state >> 8) % static_cast<std::uint32_t>(c.segments));
        }
        const cpu::SegmentShape s{c.rows, c.inner, c.segments};
        const auto g = test::random_values(c.segments * c.inner, 62);
        for (int op = 0; op < 4; ++op) {
            const auto kind = static_cast<cpu::SegmentOp>(op);
            std::vector<float> seq(static_cast<std::size_t>(c.segments * c.inner));
            std::vector<float> seq_grad(data.size());
            cpu::set_max_threads(1);
            cpu::segment_reduce_f32_sequential(data.data(), ids.data(), seq.data(), s, kind);
            cpu::segment_reduce_backward_f32_sequential(data.data(), ids.data(), seq.data(),
                                                        g.data(), seq_grad.data(), s, kind);
            std::vector<float> first_par;
            for (int threads : {2, 7, 12, 24}) {
                cpu::set_max_threads(threads);
                std::vector<float> par(seq.size()), par_grad(seq_grad.size());
                cpu::segment_reduce_f32_parallel(data.data(), ids.data(), par.data(), s, kind);
                cpu::segment_reduce_backward_f32_parallel(data.data(), ids.data(), seq.data(),
                                                          g.data(), par_grad.data(), s, kind);
                const std::string label = "op " + std::to_string(op) + " rows " +
                                          std::to_string(c.rows) + " at " +
                                          std::to_string(threads) + " threads";
                // Row blocks keep max and min exact; sum and prod may differ in the last bits.
                const bool exact = !cpu::segment_splits_rows(s) ||
                                   kind == cpu::SegmentOp::Max || kind == cpu::SegmentOp::Min;
                test::require_close(par, seq, exact ? 0.0 : 1e-6, exact ? 0.0 : 1e-6,
                                    label + ": forward");
                if (threads == 2) {
                    first_par = par;
                } else {
                    test::require_close(par, first_par, 0, 0, label + ": same at every count");
                }
                test::require_close(par_grad, seq_grad, 0, 0, label + ": backward");
            }
        }
    }
    cpu::set_max_threads(original);
}

void test_errors() {
    using E = std::invalid_argument;
    const Tensor d = Tensor::ones({4, 2});
    const Tensor ids = Tensor::from_vector(std::vector<std::int64_t>{0, 1, 2, 3}, {4});
    test::require_throws<E>([&] { unsorted_segment_sum(d, ids, 3); }, "id >= num_segments");
    test::require_throws<E>(
        [&] {
            unsorted_segment_sum(d, Tensor::from_vector(std::vector<std::int64_t>{0, -1, 0, 0}, {4}),
                                 2);
        },
        "negative id");
    test::require_throws<E>([&] { unsorted_segment_sum(d, Tensor::zeros({3}, DType::I64), 2); },
                            "ids of the wrong length");
    test::require_throws<E>([&] { unsorted_segment_sum(d, Tensor::zeros({4}), 2); },
                            "float ids");
    test::require_throws<E>([&] { unsorted_segment_sum(d, ids, -1); }, "negative num_segments");
}

} // namespace

int main() {
    return test::run("segment_test", [] {
        test_against_reference();
        test_segment_sum_sorted();
        test_special_values();
        test_parallel();
        test_errors();
    });
}
