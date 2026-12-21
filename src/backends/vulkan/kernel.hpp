// What a Vulkan kernel is written against. Everything else in backends/vulkan/core is plumbing
// that a kernel never touches.
//
// A kernel is two files:
//
//   shaders/<name>.comp   GLSL compute shader. Binding i of set 0 is the launch's i-th tensor,
//                         the push-constant block is the launch's Params struct, constant_id i is
//                         the launch's i-th specialization constant. CMake compiles it to SPIR-V
//                         and embeds it as vk::shaders::<name>.
//
//   ops/<name>.cpp        A function with the dispatcher's signature that fills Params, picks a
//                         grid, and calls vk::launch():
//
//     struct Params { std::uint32_t n, x_offset, y_offset; };   // matches the GLSL block
//
//     void relu_kernel(const detail::OpArgs& args, detail::Stream& stream) {
//         const Tensor& x = args.inputs[0];
//         const Tensor& y = args.outputs[0];
//         const Params params{vk::u32(x.numel()), vk::offset(x), vk::offset(y)};
//         vk::launch(stream, vk::shaders::relu, vk::groups_1d(x.numel(), 256),
//                    {vk::in(x), vk::out(y)}, params, {256});
//     }
//
// launch() takes care of the rest: compiling and caching the pipeline for this shader and these
// constants, a descriptor set for the buffers, barriers against earlier work, recording into the
// stream's open command buffer, keeping the buffers alive until the GPU is done with them. Data
// already lives on the device (Tensor::to / from_host put it there through the stream's copies),
// and reading the result back waits for the GPU. The kernel returns as soon as the work is queued.
#pragma once

#include "backends/vulkan/core/device.hpp"
#include "backends/vulkan/core/memory.hpp"
#include "backends/vulkan/core/stream.hpp"
#include "core/tensor_access.hpp"
#include "vulkan_shaders.hpp" // generated: one vk::shaders::<name> per shaders/<name>.comp

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace mensurflow::vk {

// The stream a kernel was handed, as the Vulkan stream it is.
inline Stream& stream_of(detail::Stream& stream) { return static_cast<Stream&>(stream); }

// The device a kernel runs on: caps() for limits, and what a kernel needs to pick a variant.
inline Device& device_of(detail::Stream& stream) { return stream_of(stream).device(); }

inline VulkanBuffer& buffer_of(const Tensor& t) {
    return static_cast<VulkanBuffer&>(detail::TensorAccess::buffer(t));
}

// ---- tensor arguments -----------------------------------------------------------------------------
// Each binds the tensor's whole allocation; the shader adds the tensor's offset (vk::offset), so a
// view that starts partway into its storage needs no copy and no alignment rule.

inline Binding in(const Tensor& t) { return {&buffer_of(t), Access::Read}; }

inline Binding out(const Tensor& t) { return {&buffer_of(t), Access::Write}; }

inline Binding inout(const Tensor& t) { return {&buffer_of(t), Access::ReadWrite}; }

// The same for a raw device buffer (the minimal API in api.hpp works without Tensors).
inline Binding in(VulkanBuffer& b) { return {&b, Access::Read}; }

inline Binding out(VulkanBuffer& b) { return {&b, Access::Write}; }

inline Binding inout(VulkanBuffer& b) { return {&b, Access::ReadWrite}; }

// ---- push-constant helpers ------------------------------------------------------------------------
// Shaders index with 32-bit integers; these reject sizes that do not fit instead of wrapping.

inline std::uint32_t u32(std::int64_t value, const char* what = "a size") {
    if (value < 0 || value > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument(std::string("Vulkan kernels index with 32 bits; ") + what +
                                    " of " + std::to_string(value) + " does not fit");
    }
    return static_cast<std::uint32_t>(value);
}

// The tensor's first element, counted in elements from the start of its buffer.
inline std::uint32_t offset(const Tensor& t) { return u32(t.offset(), "a tensor offset"); }

// ---- grids ----------------------------------------------------------------------------------------

inline std::uint32_t ceil_div(std::int64_t n, std::int64_t per_group) {
    return u32((n + per_group - 1) / per_group, "a workgroup count");
}

// Enough workgroups of `per_group` threads (or tiles) to cover n items.
inline Grid groups_1d(std::int64_t n, std::int64_t per_group) {
    return {ceil_div(n, per_group), 1, 1};
}

// A 2D grid of tiles over a rows x cols output: x walks columns, y walks rows.
inline Grid groups_2d(std::int64_t rows, std::int64_t cols, std::int64_t tile_rows,
                      std::int64_t tile_cols) {
    return {ceil_div(cols, tile_cols), ceil_div(rows, tile_rows), 1};
}

// ---- launch ---------------------------------------------------------------------------------------

// Queues one dispatch of `shader` on the stream. `Params` is the push-constant struct: plain data,
// at most 128 bytes (the size every device supports), laid out like the GLSL block (keep 4-byte
// fields, or use std430 rules for vectors).
template <typename Params>
void launch(detail::Stream& stream, const ShaderCode& shader, Grid grid,
            std::initializer_list<Binding> bindings, const Params& params,
            std::initializer_list<std::uint32_t> specialization = {}) {
    static_assert(std::is_trivially_copyable_v<Params>, "push constants must be plain data");
    static_assert(sizeof(Params) <= 128, "push constants: 128 bytes is all every device supports");
    static_assert(sizeof(Params) % 4 == 0, "push constants are a whole number of 32-bit words");
    LaunchDesc desc;
    desc.shader = &shader;
    desc.grid = grid;
    desc.bindings = bindings.begin();
    desc.binding_count = static_cast<std::uint32_t>(bindings.size());
    desc.push = &params;
    desc.push_bytes = sizeof(Params);
    desc.specialization = specialization.begin();
    desc.specialization_count = static_cast<std::uint32_t>(specialization.size());
    stream_of(stream).launch(desc);
}

// Queues dst = 0 over the whole tensor (contiguous, f32 or any 4-byte multiple).
inline void zero(detail::Stream& stream, const Tensor& t) {
    const std::size_t item = t.nbytes() / static_cast<std::size_t>(t.numel() == 0 ? 1 : t.numel());
    stream_of(stream).fill_zero(buffer_of(t), static_cast<std::size_t>(t.offset()) * item,
                                t.nbytes());
}

} // namespace mensurflow::vk
