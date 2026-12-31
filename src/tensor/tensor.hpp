// The internal part of the tensor package, used by the rest of the library. The public part is
// include/mensurflow/tensor.hpp.
#pragma once

#include <mensurflow/tensor.hpp>

#include <vector>

namespace mensurflow {

// Only the host copy exists for now. Per-device copies, each with its own "valid" flag, come with the
// first GPU backend (docs/FINAL_PLAN.md, 2.1).
struct Storage {
    std::vector<float> host;
};

// Row-major strides for a shape: the last dimension has stride 1.
Strides contiguous_strides(const Shape& shape);

// A contiguous tensor of the given shape. Values are zero, since std::vector always initializes;
// kernels that write every element may still use this instead of zeros() to say so.
Tensor empty(Shape shape);

// The first element of the view in host memory. Index it with t.strides.
float* data(const Tensor& t);

} // namespace mensurflow
