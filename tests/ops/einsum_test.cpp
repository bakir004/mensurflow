// einsum against the naive reference in tests/reference/einsum.hpp (matmul, batched matmul,
// transposes, sums, outer and dot products, attention scores, letters summed early, three
// operands, implicit output), gradients of every operand by finite differences, errors; and
// pairwise_squared_distances against a direct double loop, its clamp, the batched form and its
// gradient.
#include "gradient_check.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/einsum.hpp"
#include "test_util.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mensurflow;

namespace {

struct Case {
    std::string equation;
    std::vector<Shape> shapes;
    std::string output; // the explicit output letters, for the reference
};

void test_against_reference() {
    const std::vector<Case> cases = {
        {"ij,jk->ik", {{3, 4}, {4, 5}}, "ik"},
        {"bij,bjk->bik", {{2, 3, 4}, {2, 4, 5}}, "bik"},
        {"ij->ji", {{3, 4}}, "ji"},
        {"ij->", {{3, 4}}, ""},
        {"ij->j", {{3, 4}}, "j"},
        {"ji", {{3, 4}}, "ij"},
        {"i,j->ij", {{3}, {4}}, "ij"},
        {"i,i->", {{5}, {5}}, ""},
        {"i,i", {{5}, {5}}, ""},
        {"bhqd,bhkd->bhqk", {{2, 2, 3, 4}, {2, 2, 5, 4}}, "bhqk"},
        {"ijk,jl->il", {{2, 3, 4}, {3, 5}}, "il"},
        {"ij,jk->ki", {{3, 4}, {4, 2}}, "ki"},
        {"ab,bc,cd->ad", {{2, 3}, {3, 4}, {4, 5}}, "ad"},
        {"abc,cd,ae->bde", {{2, 3, 4}, {4, 2}, {2, 3}}, "bde"},
        {"bn,anm,bm->ba", {{2, 3}, {4, 3, 5}, {2, 5}}, "ba"},
        {" i j , j k -> i k ", {{2, 3}, {3, 2}}, "ik"},
        {"ij,kl->ijkl", {{2, 2}, {3, 2}}, "ijkl"},
    };
    std::uint32_t seed = 1;
    for (const Case& c : cases) {
        std::vector<Tensor> operands;
        std::vector<reference::EinsumOperand> ref;
        std::string lhs = c.equation.substr(0, c.equation.find("->"));
        std::string clean;
        for (char ch : lhs) {
            if (ch != ' ') {
                clean.push_back(ch);
            }
        }
        std::vector<std::string> terms(1);
        for (char ch : clean) {
            if (ch == ',') {
                terms.emplace_back();
            } else {
                terms.back().push_back(ch);
            }
        }
        for (std::size_t k = 0; k < c.shapes.size(); ++k) {
            const auto v = test::random_values(numel(c.shapes[k]), seed++);
            operands.push_back(Tensor::from_vector(v, c.shapes[k]));
            ref.push_back({terms[k], c.shapes[k], v});
        }
        const Tensor got = einsum(c.equation, operands);
        const auto want = reference::einsum(ref, c.output);
        test::require(got.numel() == static_cast<std::int64_t>(want.size()),
                      c.equation + ": size");
        test::require_close(got.to_vector<float>(), want, 1e-5, 1e-5, c.equation);

        // Gradient of every operand, by central differences (einsum is linear in each).
        const auto w = test::random_values(got.numel(), seed++);
        std::vector<Tensor> leaves;
        for (const Tensor& t : operands) {
            Tensor leaf = Tensor::from_vector(t.to_vector<float>(), t.shape());
            leaf.set_requires_grad();
            leaves.push_back(leaf);
        }
        test::weighted_loss(einsum(c.equation, leaves), w).backward();
        for (std::size_t k = 0; k < operands.size(); ++k) {
            const auto numeric = test::numeric_gradient(
                [&](const std::vector<float>& v) {
                    std::vector<Tensor> changed = operands;
                    changed[k] = Tensor::from_vector(v, operands[k].shape());
                    return einsum(c.equation, changed).to_vector<float>();
                },
                operands[k].to_vector<float>(), w, 1e-2f);
            test::require_close(leaves[k].grad().to_vector<float>(), numeric, 1e-3, 1e-3,
                                c.equation + ": gradient of operand " + std::to_string(k));
        }
    }
    // A view operand.
    const auto v = test::random_values(12, 99);
    const Tensor t = Tensor::from_vector(v, {3, 4}).transpose(0, 1);
    test::require_close(einsum("ij->ij", {t}).to_vector<float>(),
                        t.contiguous().to_vector<float>(), 0, 0, "einsum of a view");
}

void test_errors() {
    using E = std::invalid_argument;
    const Tensor a = Tensor::ones({3, 3});
    test::require_throws<E>([&] { einsum("ii->i", {a}); }, "diagonal");
    test::require_throws<E>([&] { einsum("...ij->ij", {a}); }, "ellipsis");
    test::require_throws<E>([&] { einsum("ij,jk->ik", {a}); }, "too few operands");
    test::require_throws<E>([&] { einsum("ijk->i", {a}); }, "term longer than the operand");
    test::require_throws<E>([&] { einsum("ij,jk->ik", {a, Tensor::ones({4, 2})}); },
                            "sizes differ");
    test::require_throws<E>([&] { einsum("ij->iz", {a}); }, "unknown output letter");
    test::require_throws<E>([&] { einsum("ij->ii", {a}); }, "repeated output letter");
    test::require_throws<E>([&] { einsum("ij", {}); }, "no operands");
}

std::vector<double> distances(const std::vector<float>& x, const std::vector<float>& y,
                              std::int64_t b, std::int64_t n, std::int64_t m, std::int64_t d) {
    std::vector<double> out;
    for (std::int64_t q = 0; q < b; ++q) {
        for (std::int64_t i = 0; i < n; ++i) {
            for (std::int64_t j = 0; j < m; ++j) {
                double s = 0.0;
                for (std::int64_t k = 0; k < d; ++k) {
                    const double diff =
                        static_cast<double>(x[static_cast<std::size_t>((q * n + i) * d + k)]) -
                        y[static_cast<std::size_t>((q * m + j) * d + k)];
                    s += diff * diff;
                }
                out.push_back(s);
            }
        }
    }
    return out;
}

void test_pairwise() {
    const auto x = test::random_values(7 * 5, 1);
    auto y = test::random_values(4 * 5, 2);
    // y's row 2 equals x's row 3: the distance must be exactly 0 after the clamp.
    for (int k = 0; k < 5; ++k) {
        y[static_cast<std::size_t>(2 * 5 + k)] = x[static_cast<std::size_t>(3 * 5 + k)] * 100.0f;
    }
    std::vector<float> xs = x;
    for (int k = 0; k < 5; ++k) {
        xs[static_cast<std::size_t>(3 * 5 + k)] *= 100.0f;
    }
    const Tensor tx = Tensor::from_vector(xs, {7, 5});
    const Tensor ty = Tensor::from_vector(y, {4, 5});
    const Tensor d = pairwise_squared_distances(tx, ty);
    test::require(d.shape() == (Shape{7, 4}), "pairwise shape");
    const auto got = d.to_vector<float>();
    test::require(got[3 * 4 + 2] >= 0.0f && got[3 * 4 + 2] < 1e-2f,
                  "identical rows: clamped at 0, got " + std::to_string(got[3 * 4 + 2]));
    test::require_close(got, distances(xs, y, 1, 7, 4, 5), 1e-2, 1e-4, "pairwise 2-D");

    // Batched.
    const auto bx = test::random_values(2 * 3 * 4, 3);
    const auto by = test::random_values(2 * 5 * 4, 4);
    test::require_close(pairwise_squared_distances(Tensor::from_vector(bx, {2, 3, 4}),
                                                   Tensor::from_vector(by, {2, 5, 4}))
                            .to_vector<float>(),
                        distances(bx, by, 2, 3, 5, 4), 1e-5, 1e-5, "pairwise batched");

    // Gradients against central differences.
    const auto w = test::random_values(2 * 3 * 5, 5);
    Tensor lx = Tensor::from_vector(bx, {2, 3, 4});
    Tensor ly = Tensor::from_vector(by, {2, 5, 4});
    lx.set_requires_grad();
    ly.set_requires_grad();
    test::weighted_loss(pairwise_squared_distances(lx, ly), w).backward();
    const auto nx = test::numeric_gradient(
        [&](const std::vector<float>& v) {
            return pairwise_squared_distances(Tensor::from_vector(v, {2, 3, 4}),
                                              Tensor::from_vector(by, {2, 5, 4}))
                .to_vector<float>();
        },
        bx, w, 1e-2f);
    const auto ny = test::numeric_gradient(
        [&](const std::vector<float>& v) {
            return pairwise_squared_distances(Tensor::from_vector(bx, {2, 3, 4}),
                                              Tensor::from_vector(v, {2, 5, 4}))
                .to_vector<float>();
        },
        by, w, 1e-2f);
    test::require_close(lx.grad().to_vector<float>(), nx, 2e-3, 2e-3, "pairwise gradient x");
    test::require_close(ly.grad().to_vector<float>(), ny, 2e-3, 2e-3, "pairwise gradient y");

    using E = std::invalid_argument;
    test::require_throws<E>([] { pairwise_squared_distances(Tensor::ones({3, 4}),
                                                            Tensor::ones({3, 5})); },
                            "feature sizes differ");
    test::require_throws<E>([] { pairwise_squared_distances(Tensor::ones({4}), Tensor::ones({4})); },
                            "1-D inputs");
}

} // namespace

int main() {
    return test::run("einsum_test", [] {
        test_against_reference();
        test_errors();
        test_pairwise();
    });
}
