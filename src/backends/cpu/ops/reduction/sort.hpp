// CPU sort and argsort along one axis of a contiguous float32 tensor seen as x[outer, width, inner]
// (see AxisDims in axis_reductions.hpp).
//
// The order (as PyTorch): ascending puts NaN after every number, descending puts NaN first; -0 and
// +0 are equal. The sort is stable in both directions: equal values (and NaNs) keep their input
// order. A stable sort has exactly one result, so the sequential and the parallel versions give the
// same values and indices at every thread count.
//
// Each float is mapped to an unsigned key whose integer order is the order above, and (key,
// position) pairs are sorted with an LSD radix sort (stable by construction); short lines use an
// insertion sort on the same keys. Values are read back through the indices, so they keep their
// bits (a -0 stays -0, a NaN keeps its payload).
#pragma once

#include "backends/cpu/ops/reduction/axis_reductions.hpp"

#include <cstdint>

namespace mensurflow::cpu {

// values (may be nullptr) and indices (may be nullptr) have x's shape: along the axis, the sorted
// values and the input position (0 .. width - 1) each came from.
void sort_f32_sequential(const float* x, float* values, std::int64_t* indices, AxisDims d,
                         bool descending);
// Lines across threads; a single long line (or a few) runs a parallel radix sort over fixed chunks.
void sort_f32_parallel(const float* x, float* values, std::int64_t* indices, AxisDims d,
                       bool descending);

// The gradient of sort's values: grad_x[o, indices[o, r, i], i] = grad[o, r, i]. Overwrites
// grad_x. Each position is written once, so it is exact at every thread count.
void sort_backward_f32_sequential(const float* grad, const std::int64_t* indices, float* grad_x,
                                  AxisDims d);
void sort_backward_f32_parallel(const float* grad, const std::int64_t* indices, float* grad_x,
                                AxisDims d);

} // namespace mensurflow::cpu
