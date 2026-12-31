// Device memory for the backends: making, filling, reading and freeing the device copies of a storage,
// reusing freed buffers (docs/FINAL_PLAN.md, 2.4), and counting all of it (device_stats() in
// include/mensurflow/device.hpp). The backends never move values between the host and a device
// themselves; they ask for a tensor's buffer here.
//
// When a buffer may be used again. Every buffer remembers the last batch (Vulkan submission, Metal command
// buffer) whose commands use it, and each device the last batch the GPU has finished. A freed buffer:
//   - with DeviceOptions::reuse_buffers, goes to a free list, keyed by its size;
//   - without, is destroyed once the GPU has finished its last batch.
// A buffer from the free list may be written again:
//   - by the host (an upload) only once the GPU has finished with it: a memcpy is not ordered by the GPU;
//   - by a GPU command right away on Vulkan, where a barrier always orders the new write after every earlier
//     use: the scheduler's WAR/WAW dependency inside a batch, the barrier at the start of a batch across
//     batches; on Metal while it was last used in the command buffer still being encoded, where Metal's
//     hazard tracking orders it; on CUDA always, where one stream runs everything in order.
// So a recorded command needs no reference to the storages it uses: their buffers outlive them as long as
// the GPU needs them.
#pragma once

#include "tensor/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <initializer_list>

namespace mensurflow {

// Whether s has its values on `device`: a host copy for cpu, a buffer for a GPU. Ops run only on a device
// where all their inputs do (src/ops/blas/checks.cpp); only to() and host reads add copies.
bool has_values_on(const Storage& s, Device device);

// The host copy of s, downloaded from its home device first when there is none: a read on the host
// (to_vector, item, contiguous, to(t, cpu())).
std::byte* host_values(Storage& s);

// The buffer of t's storage on `device` (a GPU). It must have one (has_values_on): this never uploads.
// The view's own offset and strides still apply: element (i, j, ...) is at t.offset + i*t.strides[0] + ...
void* device_buffer(const Tensor& t, Device device);

// A buffer for a new storage on `device`: from the free list if one fits, else newly allocated. `writer`
// says who fills it first: the GPU (an op's output) or the host (upload_into).
DeviceCopy take_buffer(Device device, size_t bytes, Writer writer);

// Writes `bytes` host bytes into the start of t's buffer on `device`, made by device_empty with
// Writer::host, counted as an upload. For ops whose output starts from host values (gemm's C).
void upload_into(const Tensor& t, Device device, const void* values, size_t bytes);

// The bytes of t's copy on `device`, after the device has run everything before, and back: for the
// kernels' status word (backends/gpu.hpp), so neither counts as a transfer in the device's stats.
void write_device(const Tensor& t, Device device, const void* values, size_t bytes);
void read_device(const Tensor& t, Device device, void* values, size_t bytes);

// The GPU commands being recorded on `device` use these tensors' buffers (a null pointer is skipped). The
// backends call it for every tensor a command binds.
void mark_used(Device device, std::initializer_list<const Tensor*> tensors);

// A backend sends the batch being recorded to the GPU: returns its number. Later, when the GPU has finished
// it (and every batch before it), the backend calls batch_finished with that number.
uint64_t batch_submitted(Device device);
void batch_finished(Device device, uint64_t batch);

// Frees every device copy of s, or keeps their buffers for reuse; the Storage destructor calls it.
void release_copies(Storage& s);

} // namespace mensurflow
