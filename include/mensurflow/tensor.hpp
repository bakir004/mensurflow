// Public part of the tensor package: the Tensor struct and the functions users call on it.
// The internal part (Storage, empty, data) is src/tensor/tensor.hpp.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace mensurflow {

using Shape = std::vector<int64_t>;
using Strides = std::vector<int64_t>; // in elements, not bytes

struct Storage; // the memory behind one or more tensors; defined in src/tensor/tensor.hpp

// A view of f32 values in a Storage. Element (i0, i1, ...) is at offset + i0*strides[0] + i1*strides[1] + ...
// Copying a Tensor copies the view, not the values: both copies share the storage. Every op returns a
// new tensor, so a shared storage is never written after it is created.
struct Tensor {
    std::shared_ptr<Storage> storage; // null for a default-constructed tensor
    int64_t offset = 0;
    Shape shape;
    Strides strides;

    float item() const; // same as mf::item(*this)
};

// Creating
Tensor tensor(std::vector<float> data, Shape shape); // data in row-major order
Tensor zeros(Shape shape);

// Reading
int64_t numel(const Shape& shape); // 1 for a 0-d shape
int64_t numel(const Tensor& t);
int rank(const Tensor& t);
bool is_contiguous(const Tensor& t); // row-major with no gaps
std::vector<float> to_vector(const Tensor& t); // every value in row-major order
float item(const Tensor& t);                   // the value of a tensor with exactly one element

// Views (no values are copied) and copies
Tensor transpose(const Tensor& t, int dim0, int dim1);
Tensor contiguous(const Tensor& t); // t itself when it is already contiguous, else a row-major copy

} // namespace mensurflow
