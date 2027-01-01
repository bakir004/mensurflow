// Public part of the tensor package: the Tensor struct and the functions users call on it.
// The internal part (Storage, empty, data) is src/tensor/tensor.hpp.
#pragma once

#include <mensurflow/device.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mensurflow {

using Shape = std::vector<int64_t>;
using Strides = std::vector<int64_t>; // in elements, not bytes

// The element type. f32 is the default and the only one the GPU kernels take; i32 and i64 are integers
// (indices from argmax, sort and the like are i64), boolean is one byte holding 0 or 1 (comparisons,
// masks). Ops never convert implicitly: inputs of different types are an error naming cast().
enum class DType : uint8_t {
    f32,
    i32,
    i64,
    boolean,
};
size_t dtype_size(DType dtype);      // bytes per element: 4, 4, 8, 1
const char* dtype_name(DType dtype); // "f32", "i32", "i64", "bool"
bool is_floating_point(DType dtype); // f32

struct Storage; // the memory behind one or more tensors; defined in src/tensor/tensor.hpp

// A view of values of one dtype in a Storage. Element (i0, i1, ...) is at offset + i0*strides[0] + i1*strides[1] + ...
// Copying a Tensor copies the view, not the values: both copies share the storage. Every op returns a
// new tensor, so a shared storage is never written after it is created.
//
// Where the values are: a tensor is made on the host (tensor(), zeros(), CPU ops) or on the GPU of the op
// that made it, and stays there. Ops never move values: an op runs where its inputs are (auto) or on the
// device the call names, and an input that is not there is an error naming the to() call that moves it.
// So the output of one GPU op feeding the next never leaves the GPU, and every transfer is in the program:
//
//   to(t, gpu(0))     host -> GPU: one upload (from another GPU: a download, then an upload); the same
//                     for metal(i), vulkan(i) and cuda(i)
//   to(t, cpu())      GPU -> host: one download, unless t's values were already read on the host
//   to_vector(t)      reading on the host: downloads a GPU tensor once; its values then stay on the host
//   item(t)           too (and so may a CPU op afterwards: a GPU tensor read on the host is on both)
//
// Nothing else moves values. device_stats() counts every upload and download.
struct Tensor {
    std::shared_ptr<Storage> storage; // null for a default-constructed tensor
    int64_t offset = 0;
    Shape shape;
    Strides strides;
    DType dtype = DType::f32;

    float item() const; // same as mf::item(*this)
};

// Creating, on the host. Data is in row-major order.
Tensor tensor(std::vector<float> data, Shape shape);
Tensor int_tensor(std::vector<int64_t> data, Shape shape, DType dtype = DType::i64); // i64 or i32
Tensor bool_tensor(std::vector<bool> data, Shape shape);
Tensor zeros(Shape shape, DType dtype = DType::f32);
Tensor ones(Shape shape, DType dtype = DType::f32);
Tensor full(Shape shape, double value, DType dtype = DType::f32); // value converted as by cast()
Tensor scalar(double value, DType dtype = DType::f32);           // a 0-d tensor, which broadcasts to any shape
Tensor empty(Shape shape, DType dtype = DType::f32); // for values written next; zero today (std::vector initializes)
Tensor eye(int64_t n, int64_t m = -1, DType dtype = DType::f32); // n x m (m = -1: n x n), 1 on the diagonal
// `numel(shape) * dtype_size(dtype)` bytes copied from `data` (row-major), e.g. a buffer of uint8_t for bool.
Tensor from_host(const void* data, Shape shape, DType dtype);

// The same shape and dtype as x, on x's device (made there: nothing is uploaded).
Tensor zeros_like(const Tensor& x);
Tensor ones_like(const Tensor& x);
Tensor full_like(const Tensor& x, double value);

// Reading
int64_t numel(const Shape& shape); // 1 for a 0-d shape
int64_t numel(const Tensor& t);
int rank(const Tensor& t);
bool is_contiguous(const Tensor& t); // row-major with no gaps
std::vector<float> to_vector(const Tensor& t);  // every value in row-major order, as floats (a GPU tensor: downloaded once)
std::vector<int64_t> to_ints(const Tensor& t);  // the same as integers (floats truncated toward zero)
float item(const Tensor& t);                    // the value of a tensor with exactly one element, as a float (likewise)
// numel(t) elements in row-major order, in t's dtype (dtype_size bytes each), into dst (downloaded once).
void copy_to_host(const Tensor& t, void* dst);
size_t itemsize(const Tensor& t);                  // dtype_size(t.dtype)
size_t nbytes(const Tensor& t);                    // numel(t) * itemsize(t)
bool shares_storage(const Tensor& a, const Tensor& b); // views of the same storage (maybe different parts)

// Shapes
Strides contiguous_strides(const Shape& shape);           // row-major: the last axis has stride 1
Shape broadcast_shapes(const Shape& a, const Shape& b);   // NumPy's rule; throws if they do not broadcast
std::string to_string(const Shape& shape);                // "[2, 3]"

// Where the values are
Device device_of(const Tensor& t);            // where t was made or moved to: cpu or a GPU
Tensor to(const Tensor& t, Device device);    // the move: the same values on `device` (t itself if already there)

// A view (no values are copied) with two axes swapped. The other views, and contiguous(), are in
// movement.hpp.
Tensor transpose(const Tensor& t, int dim0, int dim1);

} // namespace mensurflow
