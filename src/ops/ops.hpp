// What every op's controller shares (src/ops/<group>/<op>.cpp). A controller checks everything that can be
// checked from the arguments alone (shapes, dtypes, axes, the device), throws std::invalid_argument naming
// the op and the problem, picks the device, and only then calls a backend. BLAS adds its kernel
// parameters and tuning on top (src/ops/blas/blas.hpp).
#pragma once

#include <mensurflow/device.hpp>
#include <mensurflow/kernel.hpp>
#include <mensurflow/tensor.hpp>

#include <initializer_list>
#include <string>
#include <vector>

namespace mensurflow {

[[noreturn]] void op_error(const char* op, const std::string& problem); // throws std::invalid_argument

// Thrown once the arguments are valid but the chosen device has no kernel for the op (std::runtime_error,
// so it can be told apart from a bad argument). Names the to() call that moves the inputs to the CPU.
[[noreturn]] void not_implemented(const char* op, Device device);

// An op's input and its name in errors; `tensor` may be null (an absent bias).
struct NamedInput {
    const char* name;
    const Tensor* tensor;
};

// The device a call runs on: the call's device if it names one (it must be available), else where the
// first input is. A device the user chose is never changed, even if it has no kernel (not_implemented).
Device choose_device(const char* op, Device requested, std::initializer_list<NamedInput> inputs);

// Ops never move values between devices (only to() does): every input must already have its values on
// `device`. Otherwise this throws, naming the input and the to() call that moves it.
void require_inputs_on(const char* op, Device device, std::initializer_list<NamedInput> inputs);

// choose_device, then require_inputs_on: the device of an op with no kernel parameters.
Device op_device(const char* op, Device requested, std::initializer_list<NamedInput> inputs);

// A new contiguous tensor for an op's result on `device`: on the host for the CPU, else a GPU buffer the
// op's kernel fills (device_empty).
Tensor output_on(Shape shape, DType dtype, Device device);

// A tensor of `shape` filled with value on `device`, made there by a kernel, so nothing is uploaded: for
// the constants and starting values of ops built from other ops, since a GPU op takes no host tensors.
// Integers are exact over their whole range (value saturates, as cast does).
Tensor full_on(Shape shape, double value, DType dtype, Device device);
Tensor scalar_on(double value, DType dtype, Device device); // 0-d

// The integer values of a few elements t (a view) on the host, for an op that needs a count from the GPU
// (how many elements a mask selects). Reading a view on the host downloads its whole storage, so on a GPU
// t's elements are first copied out into a tensor of their own: 8 bytes move, not the storage behind them.
std::vector<int64_t> read_ints(const Tensor& t);

// ---- argument checks ----

void require_defined(const char* op, const char* name, const Tensor& t); // not a default-constructed Tensor
void require_dtype(const char* op, const char* name, const Tensor& t, std::initializer_list<DType> allowed);
void require_same_dtype(const char* op, const char* a_name, const Tensor& a, const char* b_name, const Tensor& b);
void require_rank_at_least(const char* op, const char* name, const Tensor& t, int rank);
void require_shape(const char* op, const char* name, const Tensor& t, const Shape& shape);
// An axis in [-rank, rank) as an index in [0, rank); rank 0 takes axis 0 or -1 as "the whole tensor".
int normalize_axis(const char* op, int axis, int rank);

// The shape two shapes broadcast to (NumPy: aligned from the right, each size equal or 1).
Shape broadcast_shapes(const char* op, const Shape& a, const Shape& b);

std::string dims_text(const std::vector<int64_t>& values); // "[2, 3]", like shape_text

} // namespace mensurflow
