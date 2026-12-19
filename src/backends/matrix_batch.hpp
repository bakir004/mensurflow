// Walk an expanded batch without materializing broadcast or strided GPU inputs.
#pragma once
#include "core/dispatcher.hpp"

namespace mensurflow::detail {
inline Tensor batch_matrix(Tensor t, std::int64_t index) {
    std::vector<std::int64_t> coordinates(static_cast<std::size_t>(t.dim() - 2));
    for (int d = t.dim() - 3; d >= 0; --d) {
        coordinates[d] = index % t.size(d);
        index /= t.size(d);
    }
    for (auto coordinate : coordinates) {
        t = t.select(0, coordinate);
    }
    return t;
}

template <typename Fn> void matrix_batches(const OpArgs& args, Fn&& fn) {
    const Tensor& out = args.outputs[0];
    std::int64_t count = 1;
    for (int d = 0; d < out.dim() - 2; ++d) count *= out.size(d);
    for (std::int64_t i = 0; i < count; ++i) {
        Tensor initial;
        if (args.inputs.size() > 2) initial = batch_matrix(args.inputs[2], i);
        fn(batch_matrix(args.inputs[0], i), batch_matrix(args.inputs[1], i),
           initial, batch_matrix(out, i));
    }
}
} // namespace mensurflow::detail
