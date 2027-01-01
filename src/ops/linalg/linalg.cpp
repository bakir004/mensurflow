// einsum as views, sums and batched gemms; pairwise distances as one gemm.
#include <mensurflow/blas/level2.hpp>
#include <mensurflow/elementwise.hpp>
#include <mensurflow/linalg.hpp>
#include <mensurflow/movement.hpp>
#include <mensurflow/reduction.hpp>

#include "ops/elementwise/elementwise.hpp"
#include "ops/ops.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <string>

namespace mensurflow {

// An operand with one letter per axis.
struct Labeled {
    Tensor t;
    std::string labels;
};

static bool has(const std::string& s, char c) { return s.find(c) != std::string::npos; }

// Repeated letters become one axis (the diagonal), and letters not in `keep` are summed out.
static Labeled simplify(Labeled a, const std::string& keep, const Kernel& how) {
    for (size_t i = 0; i < a.labels.size(); ++i) {
        const size_t j = a.labels.find(a.labels[i], i + 1);
        if (j != std::string::npos) { // diagonal() puts the merged axis last
            const char c = a.labels[i];
            a.t = diagonal(a.t, 0, int(i), int(j));
            a.labels.erase(j, 1);
            a.labels.erase(i, 1);
            a.labels.push_back(c);
            i = size_t(-1);
        }
    }
    std::vector<int> summed;
    std::string kept;
    for (size_t i = 0; i < a.labels.size(); ++i) {
        (has(keep, a.labels[i]) ? kept.push_back(a.labels[i]) : summed.push_back(int(i)));
    }
    if (!summed.empty()) {
        a.t = sum(a.t, summed, false, how);
        a.labels = kept;
    }
    return a;
}

// a permuted so its letters are in `order` (which has exactly a's letters).
static Tensor arranged(const Labeled& a, const std::string& order) {
    std::vector<int> axes;
    for (char c : order) {
        axes.push_back(int(a.labels.find(c)));
    }
    return permute(a.t, axes);
}

static int64_t size_of(const std::string& letters, const std::map<char, int64_t>& sizes) {
    int64_t n = 1;
    for (char c : letters) {
        n *= sizes.at(c);
    }
    return n;
}

// a and b contracted into the letters `out`: [batch, left, k] x [batch, k, right] as one batched gemm.
static Labeled contract(Labeled a, Labeled b, const std::string& out, const std::map<char, int64_t>& sizes,
                        const GemmKernel& how) {
    Kernel k;
    k.device = how.device;
    a = simplify(a, b.labels + out, k);
    b = simplify(b, a.labels + out, k);
    std::string batch, left, inner, right;
    for (char c : a.labels) {
        (has(b.labels, c) ? (has(out, c) ? batch : inner) : left).push_back(c);
    }
    for (char c : b.labels) {
        if (!has(a.labels, c)) {
            right.push_back(c);
        }
    }
    const int64_t nb = size_of(batch, sizes), nl = size_of(left, sizes), nk = size_of(inner, sizes), nr = size_of(right, sizes);
    const Tensor a3 = reshape(contiguous(arranged(a, batch + left + inner), k), {nb, nl, nk});
    const Tensor b3 = reshape(contiguous(arranged(b, batch + inner + right), k), {nb, nk, nr});
    Shape shape;
    for (char c : batch + left + right) {
        shape.push_back(sizes.at(c));
    }
    return {reshape(gemm_strided_batched(a3, b3, nullptr, {}, how), shape), batch + left + right};
}

Tensor einsum(const std::string& equation, const std::vector<Tensor>& operands, GemmKernel how) {
    std::string spec;
    for (char c : equation) {
        if (c != ' ') {
            spec.push_back(c);
        }
    }
    const size_t arrow = spec.find("->");
    std::vector<std::string> inputs;
    for (size_t start = 0, end; start <= std::min(arrow, spec.size()); start = end + 1) {
        end = std::min(spec.find(',', start), std::min(arrow, spec.size()));
        inputs.push_back(spec.substr(start, end - start));
    }
    if (inputs.size() != operands.size()) {
        op_error("einsum", "\"" + equation + "\" names " + std::to_string(inputs.size()) + " operands, " +
                               std::to_string(operands.size()) + " given");
    }
    std::map<char, int64_t> sizes, counts;
    for (size_t i = 0; i < inputs.size(); ++i) {
        require_dtype("einsum", "operand", operands[i], {DType::f32});
        if (int(inputs[i].size()) != rank(operands[i])) {
            op_error("einsum", "operand " + std::to_string(i) + " has " + std::to_string(rank(operands[i])) + " axes, \"" +
                                   inputs[i] + "\" names " + std::to_string(inputs[i].size()));
        }
        for (size_t d = 0; d < inputs[i].size(); ++d) {
            const char c = inputs[i][d];
            if (!std::isalpha(static_cast<unsigned char>(c))) {
                op_error("einsum", "only letters name axes (no \"...\"), got '" + std::string(1, c) + "'");
            }
            const auto [it, added] = sizes.emplace(c, operands[i].shape[d]);
            if (!added && it->second != operands[i].shape[d]) {
                op_error("einsum", std::string("axis '") + c + "' has sizes " + std::to_string(it->second) + " and " +
                                       std::to_string(operands[i].shape[d]));
            }
            ++counts[c];
        }
    }
    std::string out;
    if (arrow == std::string::npos) {
        for (const auto& [c, n] : counts) {
            if (n == 1) {
                out.push_back(c);
            }
        }
    } else {
        out = spec.substr(arrow + 2);
        for (char c : out) {
            if (!sizes.count(c) || std::count(out.begin(), out.end(), c) != 1) {
                op_error("einsum", std::string("output axis '") + c + "' must appear once, and in an input");
            }
        }
    }
    Kernel k;
    k.device = how.device;
    Labeled acc{operands[0], inputs[0]};
    for (size_t i = 1; i < operands.size(); ++i) {
        std::string needed = out; // letters the rest of the equation still uses
        for (size_t j = i + 1; j < inputs.size(); ++j) {
            needed += inputs[j];
        }
        std::string keep;
        for (char c : acc.labels + inputs[i]) {
            if (has(needed, c) && !has(keep, c)) {
                keep.push_back(c);
            }
        }
        acc = contract(acc, {operands[i], inputs[i]}, keep, sizes, how);
    }
    acc = simplify(acc, out, k);
    return contiguous(arranged(acc, out), k);
}

Tensor pairwise_squared_distances(const Tensor& x, const Tensor& y, GemmKernel how) {
    require_dtype("pairwise_squared_distances", "x", x, {DType::f32});
    require_dtype("pairwise_squared_distances", "y", y, {DType::f32});
    if (rank(x) != 2 || rank(y) != 2 || x.shape[1] != y.shape[1]) {
        op_error("pairwise_squared_distances", "takes x [N, D] and y [M, D], got " + shape_text(x.shape) + " and " +
                                                   shape_text(y.shape));
    }
    Kernel k;
    k.device = how.device;
    const Tensor norms = add(sum_of_squares(x, 1, true, k), reshape(sum_of_squares(y, 1, false, k), {1, y.shape[0]}), k);
    const Tensor d = gemm(x, y, &norms, {.alpha = -2, .beta = 1, .trans_b = true}, how);
    return unary(UnaryOp::clamp, d, k, 0, INFINITY);
}

} // namespace mensurflow
