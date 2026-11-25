// Naive einsum: loops over every assignment of every letter and adds the product of the operands'
// elements into the output element, in double. Only for small tests.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace reference {

struct EinsumOperand {
    std::string term;
    std::vector<std::int64_t> shape;
    std::vector<float> values;
};

inline std::vector<double> einsum(const std::vector<EinsumOperand>& operands,
                                  const std::string& output) {
    std::map<char, std::int64_t> size;
    for (const auto& op : operands) {
        for (std::size_t d = 0; d < op.term.size(); ++d) {
            size[op.term[d]] = op.shape[d];
        }
    }
    std::vector<char> letters;
    for (const auto& [c, s] : size) {
        letters.push_back(c);
    }
    std::int64_t out_count = 1;
    for (char c : output) {
        out_count *= size[c];
    }
    std::vector<double> out(static_cast<std::size_t>(out_count), 0.0);
    std::map<char, std::int64_t> index;
    for (char c : letters) {
        index[c] = 0;
    }
    auto flat = [&](const std::string& term, const std::vector<std::int64_t>& shape) {
        std::int64_t k = 0;
        for (std::size_t d = 0; d < term.size(); ++d) {
            k = k * shape[d] + index[term[d]];
        }
        return static_cast<std::size_t>(k);
    };
    std::vector<std::int64_t> out_shape;
    for (char c : output) {
        out_shape.push_back(size[c]);
    }
    for (const auto& [c, s] : size) {
        if (s == 0) {
            return out;
        }
    }
    while (true) {
        double p = 1.0;
        for (const auto& op : operands) {
            p *= op.values[flat(op.term, op.shape)];
        }
        out[flat(output, out_shape)] += p;
        // Next assignment (odometer).
        std::size_t d = letters.size();
        while (d > 0) {
            --d;
            if (++index[letters[d]] < size[letters[d]]) {
                break;
            }
            index[letters[d]] = 0;
            if (d == 0) {
                return out;
            }
        }
        if (letters.empty()) {
            return out;
        }
    }
}

} // namespace reference
