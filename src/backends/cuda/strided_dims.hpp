// A view's merged dimensions in the form the strided CUDA kernels take. Free of CUDA headers, so
// tests/ops/cuda_kernel_source_test.cpp uses it on machines without the toolkit.
#pragma once

#include "backends/cuda/kernels/strided.h"
#include "backends/merged_dims.hpp"

#include <cstddef>
#include <stdexcept>

namespace mensurflow::detail::cuda {

inline StridedDims strided_dims(const Dims& merged) {
    if (merged.sizes.size() > MF_MAX_DIMS) {
        throw std::invalid_argument("CUDA strided kernel: too many dimensions");
    }
    StridedDims dims{};
    dims.rank = static_cast<int>(merged.sizes.size());
    for (std::size_t d = 0; d < merged.sizes.size(); ++d) {
        dims.size[d] = merged.sizes[d];
        dims.stride[d] = merged.strides[d];
    }
    return dims;
}

} // namespace mensurflow::detail::cuda
