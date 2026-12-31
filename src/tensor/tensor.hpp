// The internal part of the tensor package, used by the rest of the library. The public part is
// include/mensurflow/tensor.hpp.
#pragma once

#include <mensurflow/device.hpp>
#include <mensurflow/tensor.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace mensurflow {

// One device's copy of a storage: the backend's own buffer (vulkan: a VulkanBuffer*, metal: a retained
// MTLBuffer, cuda: a device pointer), holding all `count` elements. `read_back`: made for an op's output,
// which the host may read (Vulkan picks host-cached memory). `last_use`: the last batch of GPU commands
// that uses it (src/runtime/memory.hpp); 0 if none has.
struct DeviceCopy {
    Device device;
    void* buffer = nullptr;
    size_t bytes = 0;
    bool read_back = false;
    uint64_t last_use = 0;
};

// Who writes a new device buffer first: a GPU command, or the host (an upload).
enum class Writer { gpu, host };

// The values behind one or more tensors, and where copies of them are. A storage is never written after
// it is made (every op returns a new tensor), so a copy can never be stale: "valid" only means "exists".
// Copies are made on demand by src/runtime/memory.cpp: a GPU op uploads a host-only input once and keeps
// the copy, and a host read downloads once and keeps that.
//
// A storage is bytes: the tensors viewing it say what type they are (bitcast() views the same bytes as
// another type of the same size).
struct Storage {
    int64_t bytes = 0;
    Device home = {.kind = DeviceKind::cpu}; // where the values were made: cpu, or the GPU of the op that made them
    std::vector<std::byte> host;            // the host copy, when host_valid
    bool host_valid = true;
    std::vector<DeviceCopy> copies; // at most one per device

    Storage() = default;
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
    ~Storage(); // frees the device copies
};

// A shape as text for error messages: "[2, 3]".
std::string shape_text(const Shape& shape);

// Row-major strides for a shape: the last dimension has stride 1.
Strides contiguous_strides(const Shape& shape);

// A contiguous tensor of the given shape, on the host. Values are zero, since std::vector always
// initializes; kernels that write every element may still use this instead of zeros() to say so.
Tensor empty(Shape shape, DType dtype = DType::f32);

// A contiguous tensor whose only copy is a buffer on `device` (a GPU) with no values yet (new, or reused
// with old values in it): for the output of a GPU op, which writes every element, or with Writer::host
// for values the host fills (upload_into).
Tensor device_empty(Shape shape, Device device, Writer writer = Writer::gpu, DType dtype = DType::f32);

// The first element of the view in host memory, downloaded first if the host has no copy. Index it with
// t.strides. data<T> checks nothing: the caller has checked t.dtype (int8_t/uint8_t for boolean).
void* raw_data(const Tensor& t);

// t itself when contiguous, else a row-major copy on the host (downloaded first if needed). For CPU
// kernels; the public contiguous() (movement.hpp) keeps a GPU tensor on its GPU.
Tensor host_contiguous(const Tensor& t);
template <class T>
T* data(const Tensor& t) {
    return static_cast<T*>(raw_data(t));
}

} // namespace mensurflow
