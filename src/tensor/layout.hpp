// The index space of an elementwise op, which every backend walks the same way: the output and its inputs
// (broadcast to the output's shape), with their dimensions merged where they can be. The CPU loops
// (src/backends/cpu/loop.hpp) and the GPU map kernels read it.
#pragma once

#include "tensor/tensor.hpp"

#include <array>
#include <cstdint>
#include <initializer_list>

namespace mensurflow {

constexpr int max_operands = 4;

// The index space of a map: the output (operand 0) and up to 3 inputs, each with its strides over the
// output's shape (0 where an input is broadcast) and its offset, in elements. Dimensions that every operand
// walks as one (stride[d] == stride[d + 1] * shape[d + 1]) are merged and size-1 dimensions dropped, so a
// contiguous map is one dimension.
struct MapLoop {
    Shape shape;
    std::array<Strides, max_operands> strides;
    std::array<int64_t, max_operands> offsets = {};
    int operands = 0;
};

// The map loop writing `out` from `inputs` (null entries skipped), whose shapes broadcast to out's.
MapLoop map_loop(const Tensor& out, std::initializer_list<const Tensor*> inputs);

// A map of one or two f32 inputs as the GPU map kernels read it: the Vulkan push constants, the Metal and
// CUDA kernel argument. Up to 6 dimensions after merging and 32-bit indices, 124 bytes (Vulkan guarantees
// 128 bytes of push constants). For the index (i0, i1, ...) of element i, the output element at
// o_off + sum of i_d * o_str[d] is computed from x at x_off + sum of i_d * x_str[d] and y likewise; a unary
// op passes x as y too. Strides are signed (a flip reads backwards), stored as their 32-bit two's complement,
// which unsigned arithmetic adds correctly.
constexpr int gpu_map_dims = 6;
// How a GPU map or reduce kernel is launched (src/backends/gpu.hpp makes one from a Kernel).
struct GpuLaunch {
    uint32_t block = 256; // threads per workgroup, a power of two (the reduction's tree halves it)
    uint32_t items = 1;   // elements per thread
};

struct GpuMapParams {
    uint32_t n, rank, o_off, x_off, y_off;
    float a, b;
    uint32_t shape[gpu_map_dims], o_str[gpu_map_dims], x_str[gpu_map_dims], y_str[gpu_map_dims];
    uint32_t magic[gpu_map_dims], shift[gpu_map_dims]; // dividing by shape[d] (magic_divider)
};
static_assert(sizeof(GpuMapParams) == 172);

// The multiplier and shift that divide any 32-bit n by d >= 2 in a kernel (prelude.h's mf_divide): shift is
// ceil(log2 d) and magic the low 32 bits of floor(2^(32 + shift) / d) + 1, Granlund and Montgomery's
// round-up method, exact for every 32-bit n.
void magic_divider(uint32_t d, uint32_t& magic, uint32_t& shift);

// Throws std::invalid_argument naming `op` when the map has more dimensions or elements than that.
GpuMapParams gpu_map_params(const char* op, const MapLoop& loop, float a, float b);

// ---- reductions ----

// The reduced axes of x as one strided run, if they are one: n elements `stride` apart from where each
// output's kept index starts. True when, in order, each reduced axis of size > 1 steps over the next.
bool reduced_run(const Tensor& x, const std::vector<int>& axes, int64_t& n, int64_t& stride);

// x without its reduced axes: the view of where each output's run starts (only shape, strides, offset).
Tensor kept_view(const Tensor& x, const std::vector<int>& axes);

// A reduction as the GPU reduce kernels read it, 84 bytes. Output o (contiguous) reduces the run of n
// elements `stride` apart from x_off + sum of index[d] * x_str[d] over the kept dimensions of o. One
// workgroup per output (mode 1), its run cut into groups_per_out pieces of per_group elements written to
// consecutive outputs (a first pass; the caller reduces those again); or one thread per output (mode 0) for
// short runs. The result is multiplied by scale (mean).
struct GpuReduceParams {
    uint32_t outputs, rank, x_off, n, stride, per_group, groups_per_out, mode;
    float scale;
    uint32_t shape[gpu_map_dims], x_str[gpu_map_dims];
};
static_assert(sizeof(GpuReduceParams) == 84);

// The parameters over `kept` (map_loop(out over the kept axes, {&kept_view})) for runs of n, stride apart.
GpuReduceParams gpu_reduce_params(const char* op, const MapLoop& kept, int64_t n, int64_t stride, float scale);

} // namespace mensurflow
