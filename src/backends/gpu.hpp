// The GPU kernels of the ops outside BLAS, by op, whatever the GPU: each function switches on the
// device's kind and calls that backend (metal_, vulkan_, cuda_), or throws not_implemented when the
// backend has no kernel or is not built. The controllers call these after their checks; the inputs are
// f32 and already on `device`.
#pragma once

#include "ops/elementwise/elementwise.hpp"
#include "ops/reduction/reduction.hpp"
#include "tensor/layout.hpp"

#include <mensurflow/device.hpp>
#include <mensurflow/tensor.hpp>

#include <string>
#include <vector>

namespace mensurflow {

// The GPU ops of table.def as C-like source, for the backends that compile their kernels at run time
// (Metal, CUDA): "case 1: return -x;" and so on, one case per F and N op.
std::string gpu_map_cases();

// The mf_* functions every GPU source shares: those GLSL, MSL and CUDA all lack or define differently
// (log1p, expm1, erf, pow of a negative base, NaN-propagating maximum). Written in the C subset of MSL and
// CUDA; `MF_FN` is each one's function prefix ("inline" or "__device__ inline").
extern const char* const gpu_shared_prelude;

// GpuLaunch (tensor/layout.hpp) from Kernel's block and items, with the defaults filled in. A block the
// device cannot run throws std::invalid_argument (to the tuner, an invalid point).
GpuLaunch map_launch(const Kernel& how);    // items default 1
GpuLaunch reduce_launch(const Kernel& how); // items default 16: runs are split into pieces of 4096
uint32_t map_groups(uint32_t n, GpuLaunch launch, uint32_t most); // workgroups for n elements, at most `most`
[[noreturn]] void block_too_large(const char* op, uint32_t block, uint64_t most, Device device);

// Elementwise ops write `out`, a tensor made by device_empty on how.device or a view into one; the inputs
// broadcast to out's shape.
void gpu_unary(UnaryOp op, const Tensor& out, const Tensor& x, float a, float b, const Kernel& how);
void gpu_binary(BinaryOp op, const Tensor& out, const Tensor& x, const Tensor& y, float a, float b, const Kernel& how);

// Reduces x over `axes` into the contiguous `out` (op one of the first five ReduceOps, f32, scale for
// mean). x's reduced axes must be one strided run (reduced_run); the controller copies them into one first.
// Few outputs over long runs take two passes: the runs are cut into pieces, then the pieces are reduced.
void gpu_reduce(ReduceOp op, const Tensor& out, const Tensor& x, const std::vector<int>& axes, float scale, const Kernel& how);

// The reduce kernel's body, shared by the Metal and CUDA sources (Vulkan has reduce.comp). It needs
// `unsigned int` names lid, block, wg, groups, gid, nthreads; float partial[1024] in shared memory; BARRIER;
// the int OP; x_, out_ and the params p (struct ReduceParams, also defined here as gpu_reduce_struct).
extern const char* const gpu_reduce_struct;
extern const char* const gpu_reduce_body;

} // namespace mensurflow
