// A view's dimensions as a strided kernel wants them: as few as possible.
#pragma once

#include "mensurflow/tensor.hpp"

#include <cstdint>
#include <vector>

namespace mensurflow::detail {

// The dimensions with the size-1 ones dropped and neighbours merged where the outer one steps
// exactly over the inner one, outermost first. A contiguous view becomes one dimension of stride 1.
struct Dims {
    std::vector<std::int64_t> sizes, strides;
};

// For reductions, skip the axis walked separately by the kernel.
inline Dims merged_dims(const Tensor& t, int skip_axis = -1) {
    Dims out;
    for (int d = 0; d < t.dim(); ++d) {
        if (d == skip_axis) {
            continue;
        }
        const std::int64_t size = t.size(d), stride = t.strides()[d];
        if (size == 1) {
            continue;
        }
        if (!out.sizes.empty() && out.strides.back() == stride * size) {
            out.sizes.back() *= size;
            out.strides.back() = stride;
        } else {
            out.sizes.push_back(size);
            out.strides.push_back(stride);
        }
    }
    if (out.sizes.empty()) { // a single element
        out.sizes.push_back(1);
        out.strides.push_back(1);
    }
    return out;
}

} // namespace mensurflow::detail
