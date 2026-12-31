// What the indexing controllers share with other controllers (the segment reductions in src/ops/sort/).
#pragma once

#include "backends/cpu/backend.hpp"

#include <mensurflow/kernel.hpp>
#include <mensurflow/tensor.hpp>

namespace mensurflow {

// out (a contiguous tensor on k.device holding its starting values) gets src's elements at index along
// `axis`, combined by mode, on the GPU (scatter.h): x's own values are left out of a combination unless
// include_self; indices out of range (negative ones too, unless wrap) are an index error of `op`. Returns
// the result: out, or for mean a new tensor of the averages.
Tensor gpu_scatter_along(const char* op, const Tensor& out, int axis, const Tensor& index, const Tensor& src, ScatterMode mode,
                         bool include_self, bool wrap, const Kernel& k);

} // namespace mensurflow
