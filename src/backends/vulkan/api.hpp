// The minimal Vulkan API: upload, record, submit, readback, on raw device buffers.
//
// Tensors and the dispatcher use the same machinery underneath (a Tensor's storage is a
// VulkanBuffer, kernels record through vk::launch). This header is for code that drives the GPU
// directly: tests, demos, and multi-kernel pipelines that want one explicit submit.
//
//   vk::Device& gpu = vk::device(0);
//   vk::Stream& stream = gpu.stream();
//
//   auto a = vk::upload(gpu, host_a);                  // 1. upload: allocate + host -> GPU
//   auto b = vk::upload(gpu, host_b);
//   auto d = vk::allocate(gpu, n * sizeof(float));
//
//   vk::record(stream, vk::shaders::axpby, vk::groups_1d(n, 256),   // 2. record (nothing runs)
//              {vk::in(*a), vk::in(*b), vk::out(*d)}, params, {256});
//
//   vk::Completion done = vk::submit(stream);          // 3. submit: one vkQueueSubmit, returns
//   ...                                                //    the CPU keeps working
//   done.wait();                                       //    explicit wait, or
//   auto out = vk::readback<float>(stream, *d, n);     // 4. readback (waits by itself)
//
// What the stream guarantees in between (stream.hpp has the details):
//   - commands run in the order they were recorded; a barrier between each pair orders
//     transfer -> compute (an upload before the kernel that reads it), compute -> compute (a
//     kernel before the one that reads its output) and compute -> transfer (a kernel before the
//     copy or readback of its output);
//   - a buffer and the descriptor sets that reference it stay alive until the GPU has finished
//     every command that uses it, even if the host drops its last reference earlier;
//   - an upload into a buffer the GPU may still be using waits for that use first.
//
// Uploads on unified memory (Apple silicon, integrated GPUs) are a memcpy into the mapped buffer;
// on a discrete GPU they are a staging copy recorded into the stream. Both are invisible here.
// MENSURFLOW_VULKAN_STAGING=1 forces the staging path everywhere, to test it.
#pragma once

#include "backends/vulkan/kernel.hpp"
#include "core/registry.hpp"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace mensurflow::vk {

// Vulkan device `index` as mensurflow numbers them (vulkan:0, vulkan:1, ...). Throws when there is
// no such device.
inline Device& device(int index = 0) {
    const mensurflow::Device id{DeviceType::Vulkan, index};
    auto& backend = detail::Registry::instance().get(id);
    if (index < 0 || index >= backend.device_count()) {
        throw std::out_of_range("no Vulkan device " + std::to_string(index));
    }
    return static_cast<Stream&>(backend.stream(index)).device();
}

// A device buffer of `bytes` bytes, uninitialised. Dropping the last reference returns the memory
// to the pool once the GPU has finished with it.
using DeviceBuffer = std::shared_ptr<VulkanBuffer>;

inline DeviceBuffer allocate(Device& device, std::size_t bytes) { return device.allocate(bytes); }

// ---- 1. upload ------------------------------------------------------------------------------------

// dst[offset .. offset + count) = src[0 .. count), counted in elements of T.
template <typename T>
void upload(Stream& stream, VulkanBuffer& dst, const T* src, std::size_t count,
            std::size_t offset = 0) {
    static_assert(std::is_trivially_copyable_v<T>, "upload copies plain data");
    if ((offset + count) * sizeof(T) > dst.size()) {
        throw std::out_of_range("vk::upload reaches past the end of the buffer");
    }
    stream.copy_h2d(dst, offset * sizeof(T), src, count * sizeof(T));
}

// A new buffer holding `host`.
template <typename T> DeviceBuffer upload(Device& device, const std::vector<T>& host) {
    DeviceBuffer buffer = allocate(device, host.size() * sizeof(T));
    upload(device.stream(), *buffer, host.data(), host.size());
    return buffer;
}

// ---- 2. record ------------------------------------------------------------------------------------

// Records one dispatch; see vk::launch in kernel.hpp. Nothing runs until the batch is submitted.
template <typename Params>
void record(Stream& stream, const ShaderCode& shader, Grid grid,
            std::initializer_list<Binding> bindings, const Params& params,
            std::initializer_list<std::uint32_t> specialization = {}) {
    launch(stream, shader, grid, bindings, params, specialization);
}

// Records a GPU-side copy of `bytes` bytes.
inline void record_copy(Stream& stream, const VulkanBuffer& src, VulkanBuffer& dst,
                        std::size_t bytes, std::size_t src_offset = 0, std::size_t dst_offset = 0) {
    stream.copy(src, src_offset, dst, dst_offset, bytes);
}

// ---- 3. submit ------------------------------------------------------------------------------------

// Submits everything recorded so far and returns without waiting.
inline Completion submit(Stream& stream) { return stream.flush(); }

// ---- 4. readback ----------------------------------------------------------------------------------

// dst[0 .. count) = src[offset .. offset + count), in elements of T. Waits for all work recorded
// on the stream so far (submitting it first if needed).
template <typename T>
void readback(Stream& stream, const VulkanBuffer& src, T* dst, std::size_t count,
              std::size_t offset = 0) {
    static_assert(std::is_trivially_copyable_v<T>, "readback copies plain data");
    if ((offset + count) * sizeof(T) > src.size()) {
        throw std::out_of_range("vk::readback reaches past the end of the buffer");
    }
    stream.copy_d2h(dst, src, offset * sizeof(T), count * sizeof(T));
}

template <typename T>
std::vector<T> readback(Stream& stream, const VulkanBuffer& src, std::size_t count,
                        std::size_t offset = 0) {
    std::vector<T> out(count);
    readback(stream, src, out.data(), count, offset);
    return out;
}

} // namespace mensurflow::vk
