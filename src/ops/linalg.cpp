// einsum and pairwise_squared_distances, built from existing ops; conventions in
// include/mensurflow/ops/linalg.hpp.
#include "mensurflow/ops/linalg.hpp"

#include "core/autograd.hpp"
#include "core/dispatcher.hpp"
#include "mensurflow/ops/blas.hpp"
#include "mensurflow/ops/elementwise.hpp"
#include "mensurflow/ops/reduction.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace mensurflow {

namespace {

bool has(const std::string& term, char label) { return term.find(label) != std::string::npos; }

// ---- Parsing -------------------------------------------------------------------------------

struct Equation {
    std::vector<std::string> inputs;
    std::string output;
};

Equation parse(const std::string& equation, std::size_t operand_count) {
    const std::string name = "einsum";
    std::string text;
    for (char c : equation) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            text.push_back(c);
        }
    }
    if (text.find('.') != std::string::npos) {
        throw std::invalid_argument(name + ": ellipsis (...) is not supported");
    }
    Equation eq;
    const std::size_t arrow = text.find("->");
    const std::string lhs = arrow == std::string::npos ? text : text.substr(0, arrow);
    std::string term;
    for (char c : lhs + ",") {
        if (c == ',') {
            eq.inputs.push_back(term);
            term.clear();
        } else if (std::isalpha(static_cast<unsigned char>(c))) {
            term.push_back(c);
        } else {
            throw std::invalid_argument(name + ": unexpected character '" + std::string(1, c) +
                                        "' in \"" + equation + "\"");
        }
    }
    if (eq.inputs.size() != operand_count) {
        throw std::invalid_argument(name + ": the equation has " +
                                    std::to_string(eq.inputs.size()) + " terms for " +
                                    std::to_string(operand_count) + " operands");
    }
    for (const std::string& t : eq.inputs) {
        for (std::size_t i = 0; i < t.size(); ++i) {
            if (t.find(t[i], i + 1) != std::string::npos) {
                throw std::invalid_argument(name + ": letter '" + std::string(1, t[i]) +
                                            "' repeats in term \"" + t +
                                            "\" (diagonals are not supported)");
            }
        }
    }
    if (arrow != std::string::npos) {
        eq.output = text.substr(arrow + 2);
        for (std::size_t i = 0; i < eq.output.size(); ++i) {
            const char c = eq.output[i];
            if (!std::isalpha(static_cast<unsigned char>(c))) {
                throw std::invalid_argument(name + ": unexpected character in the output term");
            }
            if (eq.output.find(c, i + 1) != std::string::npos) {
                throw std::invalid_argument(name + ": letter '" + std::string(1, c) +
                                            "' repeats in the output");
            }
            bool found = false;
            for (const std::string& t : eq.inputs) {
                found = found || has(t, c);
            }
            if (!found) {
                throw std::invalid_argument(name + ": output letter '" + std::string(1, c) +
                                            "' is in no operand");
            }
        }
    } else {
        std::map<char, int> count;
        for (const std::string& t : eq.inputs) {
            for (char c : t) {
                ++count[c];
            }
        }
        for (const auto& [c, n] : count) { // std::map: alphabetical (ASCII) order
            if (n == 1) {
                eq.output.push_back(c);
            }
        }
    }
    return eq;
}

// ---- Lowering ------------------------------------------------------------------------------

std::int64_t product(const std::vector<std::int64_t>& sizes) {
    std::int64_t p = 1;
    for (std::int64_t s : sizes) {
        p *= s;
    }
    return p;
}

// Sums away the letters of `term` that are not in `keep`; updates term.
Tensor sum_out(Tensor t, std::string& term, const std::string& keep, Execution execution) {
    for (int axis = static_cast<int>(term.size()) - 1; axis >= 0; --axis) {
        if (!has(keep, term[static_cast<std::size_t>(axis)])) {
            t = sum(t, axis, false, execution);
            term.erase(static_cast<std::size_t>(axis), 1);
        }
    }
    return t;
}

// t (letters `term`) permuted to the letters of `order` (a permutation of term), contiguous.
Tensor arrange(const Tensor& t, const std::string& term, const std::string& order) {
    if (term == order) {
        return t.contiguous();
    }
    std::vector<int> perm;
    for (char c : order) {
        perm.push_back(static_cast<int>(term.find(c)));
    }
    return t.permute(perm).contiguous();
}

// One operand: sum what the output lacks, then permute.
Tensor reduce_single(Tensor a, std::string sa, const std::string& out, Execution execution) {
    a = sum_out(a, sa, out, execution);
    return arrange(a, sa, out);
}

// Two operands to the letters `out` (every letter of out is in sa or sb).
Tensor contract(Tensor a, std::string sa, Tensor b, std::string sb, const std::string& out,
                Execution execution) {
    a = sum_out(a, sa, sb + out, execution);
    b = sum_out(b, sb, sa + out, execution);
    std::string batch, contracted, a_free, b_free;
    for (char c : out) {
        if (has(sa, c) && has(sb, c)) {
            batch.push_back(c);
        }
    }
    for (char c : sa) {
        if (has(sb, c) && !has(out, c)) {
            contracted.push_back(c);
        } else if (!has(sb, c)) {
            a_free.push_back(c);
        }
    }
    for (char c : sb) {
        if (!has(sa, c)) {
            b_free.push_back(c);
        }
    }
    auto sizes = [](const Tensor& t, const std::string& term, const std::string& letters) {
        std::vector<std::int64_t> s;
        for (char c : letters) {
            s.push_back(t.size(static_cast<int>(term.find(c))));
        }
        return s;
    };
    const auto batch_sizes = sizes(a, sa, batch);
    const auto m_sizes = sizes(a, sa, a_free);
    const auto k_sizes = sizes(a, sa, contracted);
    const auto n_sizes = sizes(b, sb, b_free);
    for (char c : contracted + batch) {
        if (a.size(static_cast<int>(sa.find(c))) != b.size(static_cast<int>(sb.find(c)))) {
            throw std::invalid_argument(std::string("einsum: letter '") + c +
                                        "' has different sizes in two operands");
        }
    }
    const std::int64_t bt = product(batch_sizes), m = product(m_sizes), k = product(k_sizes),
                       n = product(n_sizes);
    // An operand already laid out as [batch, K, M] (or [batch, N, K]) is read transposed in place
    // by the GEMM instead of being copied (attention's "bhqd,bhkd->bhqk" reads K this way).
    const bool a_transposed = sa != batch + a_free + contracted && sa == batch + contracted + a_free;
    const bool b_transposed = sb != batch + contracted + b_free && sb == batch + b_free + contracted;
    const Tensor a3 = a_transposed ? a.contiguous().view({bt, k, m})
                                   : arrange(a, sa, batch + a_free + contracted).view({bt, m, k});
    const Tensor b3 = b_transposed ? b.contiguous().view({bt, n, k})
                                   : arrange(b, sb, batch + contracted + b_free).view({bt, k, n});
    const Tensor c3 = gemm_strided_batched(a3, b3, 1.0f, nullptr, 0.0f, a_transposed, b_transposed,
                                           execution);
    Shape result_shape;
    for (const auto* part : {&batch_sizes, &m_sizes, &n_sizes}) {
        result_shape.insert(result_shape.end(), part->begin(), part->end());
    }
    return arrange(c3.view(result_shape), batch + a_free + b_free, out);
}

// Operands contracted left to right; each intermediate keeps the letters still needed.
Tensor evaluate(const std::vector<Tensor>& operands, const std::vector<std::string>& terms,
                const std::string& out, Execution execution) {
    if (operands.size() == 1) {
        return reduce_single(operands[0], terms[0], out, execution);
    }
    Tensor current = operands[0];
    std::string current_term = terms[0];
    for (std::size_t k = 1; k < operands.size(); ++k) {
        std::string target;
        if (k + 1 == operands.size()) {
            target = out;
        } else {
            std::string needed = out;
            for (std::size_t later = k + 1; later < operands.size(); ++later) {
                needed += terms[later];
            }
            for (char c : current_term + terms[k]) {
                if (has(needed, c) && !has(target, c)) {
                    target.push_back(c);
                }
            }
        }
        current = contract(current, current_term, operands[k], terms[k], target, execution);
        current_term = target;
    }
    return current;
}

} // namespace

Tensor einsum(const std::string& equation, const std::vector<Tensor>& operands,
              Execution execution) {
    if (operands.empty()) {
        throw std::invalid_argument("einsum: no operands");
    }
    const Equation eq = parse(equation, operands.size());
    std::map<char, std::int64_t> size_of;
    bool needs_grad = false;
    for (std::size_t i = 0; i < operands.size(); ++i) {
        const Tensor& t = operands[i];
        if (!t.defined() || t.dtype() != DType::F32) {
            throw std::invalid_argument("einsum: operands must be defined float32 tensors");
        }
        if (t.device() != operands[0].device()) {
            throw std::invalid_argument("einsum: operands are on different devices");
        }
        if (t.dim() != static_cast<int>(eq.inputs[i].size())) {
            throw std::invalid_argument("einsum: term \"" + eq.inputs[i] + "\" has " +
                                        std::to_string(eq.inputs[i].size()) +
                                        " letters for an operand of shape " +
                                        to_string(t.shape()));
        }
        for (std::size_t d = 0; d < eq.inputs[i].size(); ++d) {
            const char c = eq.inputs[i][d];
            const auto found = size_of.find(c);
            if (found != size_of.end() && found->second != t.size(static_cast<int>(d))) {
                throw std::invalid_argument(std::string("einsum: letter '") + c + "' is " +
                                            std::to_string(found->second) + " and " +
                                            std::to_string(t.size(static_cast<int>(d))));
            }
            size_of[c] = t.size(static_cast<int>(d));
        }
        needs_grad = needs_grad || t.requires_grad();
    }
    Tensor out;
    {
        detail::autograd::NoGradGuard guard;
        out = evaluate(operands, eq.inputs, eq.output, execution);
    }
    if (needs_grad) {
        detail::AutogradAccess::record(out, operands, [operands, eq,
                                                       execution](const Tensor& gradient) {
            detail::autograd::NoGradGuard guard;
            for (std::size_t i = 0; i < operands.size(); ++i) {
                const Tensor& t = operands[i];
                if (!t.requires_grad()) {
                    continue;
                }
                // grad_i = einsum(gradient, the other operands -> the letters of operand i that
                // occur elsewhere), then broadcast over the letters only operand i has.
                std::vector<Tensor> inputs{gradient};
                std::vector<std::string> terms{eq.output};
                std::string elsewhere = eq.output;
                for (std::size_t j = 0; j < operands.size(); ++j) {
                    if (j != i) {
                        inputs.push_back(operands[j]);
                        terms.push_back(eq.inputs[j]);
                        elsewhere += eq.inputs[j];
                    }
                }
                std::string target;
                Shape kept_shape;
                for (std::size_t d = 0; d < eq.inputs[i].size(); ++d) {
                    const char c = eq.inputs[i][d];
                    if (has(elsewhere, c)) {
                        target.push_back(c);
                        kept_shape.push_back(t.size(static_cast<int>(d)));
                    } else {
                        kept_shape.push_back(1);
                    }
                }
                Tensor g = evaluate(inputs, terms, target, execution);
                if (target.size() != eq.inputs[i].size()) {
                    g = g.view(kept_shape).expand(t.shape()).contiguous();
                }
                detail::autograd::propagate(t, g);
            }
        });
    }
    return out;
}

Tensor pairwise_squared_distances(const Tensor& x, const Tensor& y, Execution execution) {
    const std::string name = "pairwise_squared_distances";
    if (!x.defined() || !y.defined() || x.dtype() != DType::F32 || y.dtype() != DType::F32) {
        throw std::invalid_argument(name + ": x and y must be defined float32 tensors");
    }
    if (x.dim() != y.dim() || (x.dim() != 2 && x.dim() != 3)) {
        throw std::invalid_argument(name + ": x and y must both be [n, d] or [b, n, d], got " +
                                    to_string(x.shape()) + " and " + to_string(y.shape()));
    }
    if (x.size(-1) != y.size(-1) || (x.dim() == 3 && x.size(0) != y.size(0))) {
        throw std::invalid_argument(name + ": shapes " + to_string(x.shape()) + " and " +
                                    to_string(y.shape()) + " do not match");
    }
    if (x.device() != y.device()) {
        throw std::invalid_argument(name + ": x and y are on different devices");
    }
    Tensor out;
    {
        detail::autograd::NoGradGuard guard;
        // -2 x y^T from the GEMM, then the norms added and the clamp in one pass over the result.
        const Tensor xx = sum_of_squares(x, -1, false, execution); // [.., n]
        const Tensor yy = sum_of_squares(y, -1, false, execution); // [.., m]
        out = gemm_strided_batched(x, y, -2.0f, nullptr, 0.0f, false, true, execution);
        detail::dispatch(detail::OpId::PairwiseDistanceFinish, {{xx, yy}, {out}}, execution);
    }
    if (x.requires_grad() || y.requires_grad()) {
        // The mask is a copy, so the node does not keep its own output alive.
        const Tensor zero = Tensor::zeros({}, DType::F32, x.device());
        const Tensor active = gt(out, zero, execution);
        detail::AutogradAccess::record(
            out, {x, y}, [x, y, active, zero, execution](const Tensor& gradient) {
                detail::autograd::NoGradGuard guard;
                const Tensor g = where(active, gradient, zero, execution);
                const Tensor two = Tensor::full({}, 2.0, DType::F32, x.device());
                if (x.requires_grad()) {
                    // 2 (rowsum(G) x - G y)
                    const Tensor gy_ = gemm_strided_batched(g, y, 1.0f, nullptr, 0.0f, false,
                                                            false, execution);
                    detail::autograd::propagate(
                        x, mul(sub(mul(sum(g, -1, true, execution), x, execution), gy_, execution),
                               two, execution));
                }
                if (y.requires_grad()) {
                    // 2 (colsum(G) y - G^T x)
                    const Tensor gx_ = gemm_strided_batched(g, x, 1.0f, nullptr, 0.0f, true, false,
                                                            execution);
                    detail::autograd::propagate(
                        y, mul(sub(mul(sum(g, -2, false, execution).unsqueeze(-1), y, execution),
                                   gx_, execution),
                               two, execution));
                }
            });
    }
    return out;
}

} // namespace mensurflow
