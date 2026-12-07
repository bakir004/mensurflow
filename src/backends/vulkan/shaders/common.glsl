// Shared by every mensurflow compute shader:  #include "common.glsl"
//
// Conventions the C++ side (backends/vulkan/kernel.hpp) relies on:
//   - binding i of set 0 is the i-th tensor passed to vk::launch, always a std430 storage buffer
//     that holds the tensor's whole allocation; add the tensor's element offset (a push constant)
//     before indexing.
//   - the push-constant block mirrors the kernel's C++ Params struct field by field.
//   - constant_id i is the i-th specialization constant passed to vk::launch. Use
//     `layout(local_size_x_id = 0) in;` to let the host choose the workgroup size.
//   - Never return before a barrier(): threads outside the data still have to reach it.

#define MF_INPUT(index, type, name)                                                                \
    layout(set = 0, binding = index, std430) readonly buffer name##_buffer { type name[]; };

#define MF_OUTPUT(index, type, name)                                                               \
    layout(set = 0, binding = index, std430) writeonly buffer name##_buffer { type name[]; };

#define MF_INOUT(index, type, name)                                                                \
    layout(set = 0, binding = index, std430) buffer name##_buffer { type name[]; };
