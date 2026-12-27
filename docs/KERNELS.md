# ML Kernel Implementation Roadmap

## Goal and scope

Provide the operations needed to express useful ML algorithms as tensor graphs.
Start with dense inference and classical ML, then add training, convolutional
networks, and transformers if time permits. Full PyTorch compatibility is not a
goal.

**Priority order:** P0 → P1 → P2 → P3 → P4 → P5. Complete and test a smaller
set before expanding. CPU reference implementations come first; GPU
implementations follow for the selected backend. Not every operation needs a
standalone GPU kernel: some are metadata-only, compositions, or fused
implementations.

## Shared tensor contract

Before adding many operations, agree on:

* Float32 first; integer indices and boolean masks when indexing is introduced.
* Contiguous row-major storage first; explicit copies for unsupported layouts.
* Exact shape checks and documented scalar broadcasting initially; general
NumPy-style trailing-dimension broadcasting later.
* Explicit reduction axes and `keepdim`; full-tensor reductions can come first.
* Defined behavior for empty tensors, invalid axes, division by zero, and NaN/Inf.
* Out-of-place graph operations initially. In-place updates require alias and
lifetime rules, especially for training.
* Stable numerical formulas, operation-specific tolerances, and no promise of
bit-identical CPU/GPU reductions.

## Current implementation status

### GPU matrix family

| Operation | CUDA | Vulkan |
|---|---|---|
| `matmul` | cuBLAS SGEMM; row/column-major views read directly, other strides packed on device | Existing tunable tiled shader for contiguous inputs; tiled strided path for views |
| `gemm` | Matrix family owns alpha/beta and optional C; no separate scaling kernel required | Tiled shader with alpha/beta epilogue and strided C |
| `gemm_strided_batched` | One cuBLAS strided-batched call for regular batches; per-matrix device fallback for irregular layouts | One tiled dispatch for a single batch dimension within the device's grid limit; per-matrix dispatch for other batch shapes |

F32 forward execution only on GPUs; the existing autograd engine remains CPU-only.
The matrix family accepts empty products, offsets, transposes, sliced/expanded
views, and optional broadcast C for batched GEMM. CUDA retains matrix buffers and
packing workspace until its completion event; Vulkan uses stream-owned bindings.
No intermediate host packing/readback is needed for these operations. The
`gpu_matrix_test` target checks scalar references on every available supported
backend; `--require-gpus` requires both CUDA and Vulkan instead of skipping them.
See the [matrix handoff](benchmarks/asja-rtx3060-matrix-2026-12-19.md) for local
verification, measurements and limitations.

### GPU BLAS level 2: `matvec`, `gemv`, `ger`

| Operation | CUDA | Vulkan |
|---|---|---|
| `matvec` | `cublasSgemv` | `gemv.comp` (alpha 1, beta 0) |
| `gemv` | `cublasSgemv`; alpha/beta epilogue in the call, y copied into the output first | `gemv.comp`: lanes per output and thread layout chosen per call; split reduction with a second pass for few outputs |
| `ger` | `cublasSger` on the transposed (column-major) output; a copied in first, or zeros | `ger.comp`: one thread per output element; for a transposed `a`, 32 x 32 tiles through shared memory in diagonal order |

F32 forward on both GPUs (not differentiable, as on the CPU). Operands are read in place with
their strides: a row-major, transposed or sliced matrix, a strided vector. CUDA passes those to
cuBLAS as a leading dimension and transpose flag or a vector increment, and packs only what cuBLAS
cannot address (stride-0 broadcasts, matrices strided in both dimensions) with device-to-device
copies. Vulkan reads every non-negative stride directly. Nothing passes through the host:
`Tensor::contiguous()` on a GPU still gathers through the host, so the ops no longer call it for
CUDA and Vulkan inputs. Empty reductions (K = 0) give zeros or `beta * y` on the device. With
`beta = 0`, `gemv` never reads y, so a NaN in it does not reach the result (as BLAS and
`torch.addmv`). With `alpha = 0`, BLAS (so cuBLAS) need not read A or x, so NaN or Inf there
may give `beta * y` on CUDA where the CPU and Vulkan give NaN; finite inputs agree.

The Vulkan `gemv` keeps every thread of a 256-thread workgroup busy. The lanes of one output walk
the operand's contiguous dimension: the reduction for a row-major A (about `k / 4` lanes, up to 256),
or the outputs for its transpose (lanes chosen so that `m * lanes` approaches 32K threads, at most
32). Each lane keeps four sums for four loads in flight, and the lanes combine in shared memory.
When there are too few workgroups (a single row, short and wide matrices), the reduction is split
into chunks on the grid's y axis: partial sums go to a `[chunks, m]` scratch tensor, and a second
dispatch of the same shader sums its columns with alpha and beta. The Vulkan `ger` writes the
output row by row. When `a`'s columns are contiguous (a transposed view), it reads `a` in tiles down
the columns instead. The tiles go to workgroups along diagonals, so that power-of-two strides do
not send all reads to one memory channel. The rules are measured on an RX 5700; see the
[level-2 report](benchmarks/vgastan-rx5700-level2-2026-12-20.md), which also has the benchmarks. CUDA retains inputs, outputs and packing workspace until its completion event
(`retaining_kernel` in `cuda/backend.cpp`, shared with the matrix family); Vulkan keeps the bindings
alive until the batch finishes, as for every kernel.

`gpu_level2_test` checks every available backend against a float64 reference and PyTorch's
answers (`tests/reference/level2_torch.py`). It covers both transposes, alpha and beta, every view
kind, empty and NaN/Inf cases and rejected arguments. It also checks inputs released before their
result is read, and a 48-op GPU-resident chain: 0 submits, waits and transfers on Vulkan until the
results are read. `--require-cuda`, `--require-vulkan` and `--require-validation` turn a missing
device or missing synchronization validation into a failure.

### GPU BLAS level 1: `dot`, `scal`, `asum`, `nrm2`, `copy`

| Operation | CUDA | Vulkan |
|---|---|---|
| `dot` | `cublasSdot`, result in device memory | `level1_reduce.comp` |
| `asum` | `cublasSasum`, result in device memory | `level1_reduce.comp` |
| `nrm2` | `cublasSnrm2` (cuBLAS scales its sums), result in device memory | `level1_reduce.comp`: three scaled sums of squares (reference BLAS `snrm2`) |
| `scal` | x packed into the output on the device, then `cublasSscal` in place | `scal.comp` |
| `copy` | one device-to-device copy, one 2-D copy where the rows are contiguous, or one launch of the `copy_strided` kernel (`pack.cpp`) | a transfer command (`vkCmdCopyBuffer`) for a contiguous view; `strided_copy.comp` otherwise |

F32 forward on both GPUs (not differentiable, as on the CPU). Inputs are read in place with their
strides: offsets, every n-th element and, on Vulkan, broadcasts (stride 0). CUDA passes a positive
stride to cuBLAS as the increment and packs a broadcast on the device first, as for level 2.
`copy` takes any view of any rank: transposed, sliced, broadcast, overlapping, permuted. It copies
32-bit words, so NaN payloads and `-0.0` arrive unchanged. Nothing passes through the host: the ops
no longer call `Tensor::contiguous()` for CUDA and Vulkan inputs. The scalar results of `dot`,
`asum` and `nrm2` stay on the device until they are read. Empty inputs give a zero (or an empty
tensor) without a kernel, as on the CPU.

The Vulkan reductions use 256-thread workgroups. Each thread keeps its own sums over a
grid-stride loop, and the workgroup adds them in shared memory as a tree. A vector of up to 2048
elements takes one workgroup and one dispatch. A longer one takes one workgroup per 2048 elements,
at most 256, which write their partial sums to a scratch tensor; a second dispatch of the same
shader adds them up. The scheduler sees the scratch written by the first dispatch and read by the
second, so the barrier between them comes from the declared bindings. The reductions of
different vectors are independent and share dependency levels.

`nrm2` follows the reference BLAS `snrm2` (Anderson, ACM TOMS 2017), since GPUs have no cheap
float64. Values above 2^52 are scaled by 2^-76 and values below 2^-63 by 2^75, each into its own
sum of squares; the three sums combine at the end. The scaling is exact and nothing overflows or
underflows on the way, so `nrm2` of `{3e30, 4e30}` is `5e30` and of `{3e-30, 4e-30}` is `5e-30`.
PyTorch's float32 `vector_norm` gives `inf` and `0` for those. The scaling uses `ldexp`, not a
multiplication by a constant. `glslc -O` rewrote `(v * 2^-76)^2` as `v^2 * 2^-152`, whose
constant is 0 in float32, and so dropped the big values. NaN reaches the result. An infinity
gives `+Inf` unless there is also a NaN.
Denormal inputs may be flushed to zero by a GPU; the CPU (float64 sums) keeps them.

NaN and Inf follow IEEE arithmetic on every device: `Inf * 0` and `Inf - Inf` in `dot` give NaN,
`asum` and `nrm2` of `-Inf` give `+Inf`. With `alpha = 0`, `scal` gives NaN for NaN and Inf
elements on the CPU and Vulkan. BLAS (so cuBLAS) may skip reading x then and give zeros. That
case is left out of the CUDA test, as for `gemv`. CUDA keeps inputs, outputs and packing
workspace alive until its completion event (`retaining_kernel`); Vulkan keeps the bindings alive
until the batch finishes.

`gpu_level1_test` checks every available backend against a float64 reference and PyTorch's
answers (`tests/reference/level1_torch.py`). It covers:

- lengths 1 to 3,000,001 around the workgroup and single-pass limits;
- contiguous, offset, stepped and broadcast vectors, and 17 view kinds for `copy` up to 9-D,
  checked bit for bit;
- cancellation and magnitudes from 1e-15 to 1e15;
- `nrm2` across the whole float range;
- NaN/Inf, empty inputs and rejected arguments;
- inputs released before their result is read;
- a 60-op GPU-resident chain: 0 submits and 0 host waits on Vulkan until the results are read,
  with 28 dependency levels instead of 96.

`--require-cuda`, `--require-vulkan` and `--require-validation` turn a missing device or missing
synchronization validation into a failure. See the
[level-1 report](benchmarks/aldin-ryzen5-7430u-level1-2026-12-20.md) for the verification and
the benchmarks.

### The eleven BLAS operations on GPUs

| Operation | CUDA | Vulkan | Owner |
|---|---|---|---|
| `dot`, `scal`, `asum`, `nrm2`, `copy` | cuBLAS, device-side copies | own shaders, transfer command | Aldin |
| `matvec`, `gemv`, `ger` | cuBLAS | own shaders | Vedad |
| `matmul`, `gemm`, `gemm_strided_batched` | cuBLAS | own shaders | Asja |

"—" is a NotImplemented error on that device, never a silent CPU fallback. As of the level-2
report, the Vulkan level-2 and matrix rows pass with synchronization validation and zero
validation errors on an AMD RX 5700 as well as Asja's NVIDIA RTX 3060. The level-1 row has so far
passed the same strict run on an AMD Radeon integrated GPU (Ryzen 5 7430U), with the level-2 test
alongside, and since 2026-12-27 on the RX 5700 and the RTX 3060. On the RTX 3060 the CUDA rows of all
three families passed their strict tests that day ([report](benchmarks/asja-rtx3060-2026-12-27.md)).

### GPU elementwise: `relu` on CUDA

`relu` is the first CUDA kernel of our own; cuBLAS has nothing that expresses it.

- **Source:** `src/backends/cuda/kernels/elementwise.cu`, embedded in the library as text. NVRTC
  compiles it for the device's architecture on the first call in a process (`cuda/jit.cpp`), and the
  CUDA runtime loads and launches it. The build needs no nvcc, but does need CUDA 12.9 or newer. At run
  time the NVRTC DLL must be on the path, next to cuBLAS's in the toolkit's `bin`.
- **Values:** the CPU's rule, `x < 0 ? 0 : x`, bit for bit: negatives become +0; NaN payloads, `-0`,
  infinities and denormals pass through (denormals are not flushed).
- **Views:** read in place with their strides (offset, stepped, transposed, broadcast, overlapping),
  one thread per output element. A contiguous view uses a kernel without the index arithmetic. The op
  layer does not call `Tensor::contiguous()` for CUDA's `relu`, which would go through the host.
- **Residency:** `relu(matmul(a, b))` queues two kernels with no host copy or wait until the result is
  read. `stream_stats` now counts kernels, host copies and waits on CUDA.
- **Scope:** F32 forward only. `relu_backward` has no CUDA kernel, and Vulkan and Metal have no `relu`:
  those calls are `NotImplemented`.

The same file has `copy_strided`, which packs strided views for level 1 and level 2 (`cuda/pack.cpp`)
in one launch. It replaced one `cudaMemcpy2DAsync` per row or column.

Tests:

- `gpu_relu_test [--require-cuda]`: the public API on every device, bit for bit.
- `cuda_kernel_source_test`: runs the kernel source on the CPU, thread by thread, in any build.
- `cuda_jit_test`: compiles it with NVRTC; needs the toolkit but no GPU.

As of 2026-12-27 both kernels have been compiled and linked against CUDA 13.4 but **have not run on a
GPU**. The RTX 3060 run is pending; see the
[report](benchmarks/vgastan-rx5700-relu-scheduling-2026-12-27.md).

### CPU, CUDA and Metal operation table

What exists today. Operations take `Tensor`s (`mensurflow::` namespace; arithmetic uses float32) and an
optional `Execution` (`CPU`, `GPU`, or `Auto`, which runs where the inputs live; see
`include/mensurflow/transfer.hpp`) that tells the dispatcher where to run. CPU kernels are in
`src/backends/cpu/ops/{blas,gemm,elementwise,reduction,movement,random,indexing,conv,softmax,loss}/` (the optimizers and normalization are `src/backends/cpu/ops/optimizer.cpp` and `normalization.cpp`); each is one loop that OpenMP
parallelizes through `MENSURFLOW_PARALLEL_FOR`, except `matmul`, `max`, `min` and the batched GEMM,
which have separate sequential and parallel versions. The functions added in the week of 2026-11-11
by Asja (`conv2d`, `max_pool2d`, `avg_pool2d`, `argmin`, `var`, `std`) have a `*_sequential` kernel
(the correctness baseline) and a `*_parallel` one built on `parallel_for` / `parallel_sum` in
`src/backends/cpu/parallel.hpp` (no pragmas in the kernels; the pieces run on the GEMM's thread
pool). Their splits depend only on the shape, so each gives the same bits at every thread count.
Measured results are in [BENCHMARKS.md](BENCHMARKS.md) and the per-person files in [docs/benchmarks/](benchmarks/), e.g. [asja-ryzen9-5900x-2026-11-14.md](benchmarks/asja-ryzen9-5900x-2026-11-14.md).

|Operation|CPU|CUDA|Metal|
|-|-|-|-|
|`add`, `sub`, `mul`|OpenMP, with broadcasting|cuBLAS (copy + axpy, `sdgmm`)|MPSGraph, untested|
|`div`|OpenMP, with broadcasting|—|MPSGraph, untested|
|`neg`, `abs`, `square`|OpenMP, float32; tensor views supported|—|—|
|`relu`|OpenMP, float32; tensor views supported|own kernel, strided views in place (GPU run pending)|—|
|`sqrt`, `exp`, `sigmoid`|OpenMP, float32; tensor views supported|—|—|
|`axpy`, `bias_add`|OpenMP, float32; tensor views supported|—|—|
|`cast`|OpenMP, F32/I32/F16/BF16; tensor views supported, forward only|—|—|
|`dot`|OpenMP, double accumulation|`cublasSdot` (strided views in place)|MPSGraph, untested|
|`matvec`|OpenMP, double accumulation per row|`cublasSgemv`|—|
|`sum`, `mean`, `max`|OpenMP, float32; full and arbitrary-axis reductions|—|—|
|`argmax`|OpenMP, last-axis float32 input with int64 output|—|—|
|`argmin`|`*_sequential` and `*_parallel` (rows across threads; rows longer than 16384 split into blocks merged in order), exactly the sequential result; last-axis float32 input with int64 output; argmax's rules (ties select the first index, the first NaN wins); forward only (not differentiable)|—|—|
|`var`, `std`|`*_sequential` and `*_parallel` (the axis cut into fixed blocks of about 32K elements merged with Chan's formula; contiguous axes as 8 interleaved Welford lanes, strided axes 256 output positions at a time; same bits at every thread count), float32, any axis with `keepdim`; one-pass Welford in double; `correction` (default 1); NaN when `count - correction <= 0`; forward, backward and CPU autograd; see [CPU variance and standard deviation](#cpu-variance-and-standard-deviation)|—|—|
|`matmul`|packed AVX2/FMA GEMM on our own thread pool (without AVX2: a cache-blocked loop whose tile sizes are set with `cpu::set_matmul_blocking`); at or above OpenBLAS 0.3.34 on the measured shapes (Ryzen 9 5900X, see [MATMUL_OPTIMIZATION.md](MATMUL_OPTIMIZATION.md)); CPU autograd backward|—|own shaders: simdgroup_matrix tiles (default, 0.76-0.89x MPS from 1024^3, faster below), a plain tiled kernel, or MPS; tile sizes set with `metal::set_metal_gemm_config` (see `matmul_tile_benchmark`)|
|`gemm`|alpha, beta and transposes|—|—|
|`gemm_strided_batched`|packed GEMM per matrix; batch broadcasting, transposes, alpha/beta; threads split the batch or each matrix|—|—|
|`scal`, `asum`, `nrm2`, `copy`|OpenMP, float32 (double accumulation for `asum` and `nrm2`)|cuBLAS (`sscal`, `sasum`, `snrm2`), device-side copies; see [GPU BLAS level 1](#gpu-blas-level-1-dot-scal-asum-nrm2-copy)|—|
|`gemv`|OpenMP, double accumulation per output; transposes, alpha and beta|`cublasSgemv`|—|
|`ger`|OpenMP, rows split across threads|`cublasSger`|—|
|`pow`, `minimum`, `maximum`|OpenMP, with broadcasting|—|—|
|`erf`, `floor`, `ceil`, `round`, `trunc`, `sign`|OpenMP, F32 forward with ties to even for rounding|—|—|
|`log1p`, `expm1`, `log2`, `log10`, `tan`, `sinh`, `cosh`, `asin`, `acos`, `atan`, `atan2`, `asinh`, `acosh`, `atanh`|OpenMP, F32 forward with broadcasting for atan2|—|—|
|`remainder`, `fmod`, `floor_div`|OpenMP, F32 forward with broadcasting and the sign rules below|—|—|
|`isnan`, `isinf`|OpenMP, F32 input and Bool output|—|—|
|`logical_and`, `logical_or`, `logical_xor`, `logical_not`|OpenMP, Bool inputs and output with binary broadcasting|—|—|
|`add_n`|OpenMP, F32 forward in one pass over identically shaped inputs, summed in argument order|—|—|
|`bucketize`, `searchsorted`|OpenMP, F32 to I64 binary search with left or right insertion and batched boundaries for searchsorted|—|—|
|`log`, `rsqrt`, `tanh`, `sin`, `cos`, `reciprocal`, `clamp`|OpenMP, float32|—|—|
|`leaky_relu`, `elu`, `softplus`|OpenMP, float32; CPU autograd through `leaky_relu_backward` / `elu_backward` / `softplus_backward` (since 2026-12-01; torch's derivatives at the kinks and for NaN)|—|—|
|`gelu`, `silu`|OpenMP, float32; CPU autograd through `gelu_backward` / `silu_backward` (the `relu`, `sigmoid` and `tanh` nodes also run their backward kernels now instead of a host loop)|—|—|
|`hardswish`, `hardsigmoid`, `relu6`, `hardtanh`, `prelu`, `squared_relu`|OpenMP, F32 forward with a shared or per-channel slope for PReLU|—|—|
|`selu`, `celu`, `mish`, `softsign`, `hardshrink`, `softshrink`, `thresholded_relu`|OpenMP, F32 forward|—|—|
|`bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not`|OpenMP, I32, I64 and Bool, with same-dtype broadcasting for binary ops|—|—|
|`shift_left`, `shift_right`|OpenMP, I32 and I64. Left shifts discard overflow bits and right shifts extend the sign bit. Negative or out-of-range counts give zero on the left and sign fill on the right|—|—|
|`relu`, `sigmoid`, `tanh`, `gelu`, `silu`, `leaky_relu`, `elu`, `softplus` backward|OpenMP, float32; `elu` and `softplus` with the AVX2 exponential (scalar twin elsewhere, same bits)|—|—|
|`eq`, `ne`, `lt`, `le`, `gt`, `ge`, `where`|OpenMP, with broadcasting; Bool masks; `eq` also supports I64 inputs|—|—|
|`min`, `prod`|OpenMP, float32; full and arbitrary-axis reductions|—|—|
|`concat`, `pad`|OpenMP, memcpy pieces and vectorized fills; `pad` in constant mode, CPU autograd|—|—|
|`gather`, `index_select`|CPU, integer indices; CPU autograd through `gather_backward` / `index_select_backward`|—|—|
|`gather_backward`, `index_select_backward`|`*_sequential` and `*_parallel`: zeros of the input's shape plus the gradient added at the gathered positions, in index order (repeated indices add up); one task per (line, column chunk) or, for few lines with a long axis, per range of target rows after a stable counting sort; same bits at every thread count; see [CPU shape, indexing and scatter ops](#cpu-shape-indexing-and-scatter-ops)|—|—|
|`sum_to_shape`|`*_sequential` and `*_parallel`: merged kept/summed dimensions, double sums over (output vector, column chunk, summed chunk) tasks fixed by the shape, chunk partials added in order (a summed innermost dimension in eight double lanes, SSE2 where available, since 2026-12-01); same bits at every thread count; CPU autograd (its backward is `expand`); autograd's internal `reduce_gradient` now calls it instead of a host loop|—|—|
|`flip`, `roll`, `repeat`, `pad` (reflect, replicate)|`*_sequential` and `*_parallel` of one remapping copy (`cpu::Remap`): per-dimension index maps, trailing identity dimensions copied as one block, the last mapped dimension cut into runs of step +1 (memcpy), -1 and 0, and output rows cut into 16K-float pieces so that even one long row is shared; CPU autograd (flip / roll by their inverse, repeat by `sum_to_shape`, padding by `index_select_backward` per padded dimension)|—|—|
|`tril`, `triu`|`*_sequential` and `*_parallel`, one task per matrix row (copy the kept part, zero the rest); any `diagonal`; batches of matrices; CPU autograd|—|—|
|`stack`, `unstack`|`stack`: `concat` of `unsqueeze` views, CPU autograd per input; `unstack`: `select` views (no kernel)|—|—|
|`arange`|`*_sequential` and `*_parallel`, F32 (start + i * step in double, rounded once) and I64|—|—|
|`select_scatter`, `slice_scatter`, `diagonal_scatter`|`*_sequential` and `*_parallel` of one strided-view write (copy x, then src into the view, a row of the last dimension at a time with the row offsets from an odometer, so a slice with a step costs no division per element); the same kernel writes the gradients of `select`, `slice` and `diagonal` (the `slice` gradient was a host loop); CPU autograd for x and src|—|—|
|`scatter`, `scatter_reduce`|`*_sequential` and `*_parallel`, one task per (line, column chunk) of the index (a fast path for scatters along the last indexed dimension); duplicates combined in row-major index order (`scatter`: the last write wins); `sum`, `prod`, `mean`, `amax`, `amin` with `include_self`; CPU autograd for x and src except `prod`|—|—|
|`index_put`|`*_sequential` and `*_parallel`: target rows grouped by a stable counting sort (comparison sort for huge targets), one task per (target row, column chunk); `accumulate` adds in index order, otherwise the last write wins; broadcast indices and values; CPU autograd for x and values|—|—|
|`masked_select`, `masked_scatter`, `nonzero`|`*_sequential` and `*_parallel` in two passes (count per fixed 64K-element block, then write from the prefix-sum offsets); the output size is known before it is allocated; Bool masks (`nonzero` also F32); CPU autograd for the two masked ops|—|—|
|`hardmax`|`*_sequential` and `*_parallel`, any axis; argmax's tie and NaN rules; forward only|—|—|
|`randperm`|`*_sequential` and `*_parallel`: a 64-bit Philox key per index, sorted by a counting pass on the top 8 bits and a counting pass plus insertion sort per bucket; the same permutation at every thread count|—|—|
|`xavier_uniform`, `xavier_normal`, `kaiming_uniform`, `kaiming_normal`|`uniform` / `normal` with torch's fan and gain formulas (`fans`, `calculate_gain`)|—|—|
|`clip_grad_norm`|`*_sequential` and `*_parallel` norm (8 float lanes per 1024 elements, double across blocks fixed by the size) and scale; in place when no other tensor shares the gradient, a scaled copy otherwise; same total at every thread count|—|—|
|`group_norm`, `instance_norm`|`*_sequential` and `*_parallel`, one task per (sample, group) line, two passes over it (mean and variance in one pass from sums shifted by the line's first element, then the output); weight/bias gradients summed per (sample, channel) and then over samples in order; forward, backward and CPU autograd; same bits at every thread count|—|—|
|`uniform`, `normal`, `bernoulli`|OpenMP over Philox4x32-10 blocks; seeded F32 output, sample offsets, same stream at every thread count; forward only|—|—|
|`dropout`|OpenMP, F32 forward/backward and CPU autograd; saved Bool mask, inverted scaling and explicit train/eval|—|—|
|`one_hot`|OpenMP, I64 indices and output; arbitrary-rank indices, explicit class count; forward only|—|—|
|`embedding`|OpenMP, F32 weights/output and I64 indices; forward/backward and CPU autograd; repeated-index gradients accumulate deterministically|—|—|
|`conv2d`|`*_sequential` and `*_parallel`, float32 NCHW. Parallel, three strategies chosen by thread count and shape (`conv2d_forward_strategy`, `conv2d_backward_data_strategy`): folded (im2col of a batch chunk of at most 32 MB on all threads, one large packed GEMM), whole images per thread, and (forward only) tiles of output pixels (each thread runs im2col of a tile of at most 384 pixels into its own buffer, the single-threaded GEMM and the bias); tiles for batches below the core count, short depths (K <= 170) and layers with <= 64 output channels, whole images for 1x1/stride 1 layers and small images when the batch spreads evenly over the cores (busiest thread at most 1.25x the average), folded otherwise; whole images and tiles run on at most one thread per physical core, each pinned to its core (`parallel_for_pinned`); col2im one task per (image, channel) plane; weight gradient in fixed image groups or one folded GEMM, no atomics; same bits at every thread count. Sequential: im2col + single-threaded packed GEMM per image; stride and zero padding per dimension, optional bias; dilation 1 and groups 1 only; forward, backward (data via col2im, weight, bias) and CPU autograd; see [CPU convolution and pooling](#cpu-convolution-and-pooling)|—|—|
|`max_pool2d`|`*_sequential` and `*_parallel` (one task per output row, with AVX2 chosen at run time 8 output columns at a time, lane by lane with the sequential tie and NaN rules; columns whose window touches the padding stay scalar; backward one task per plane, so the scatter through the indices never races), float32 NCHW; exactly the sequential results at every thread count; kernel, stride (default = kernel) and zero padding per dimension; I64 indices saved per output element; forward, backward (scatter-add through the indices) and CPU autograd|—|—|
|`avg_pool2d`|`*_sequential` and `*_parallel` (one task per output row; backward gathers per input row, adding in the sequential scatter's order), float32 NCHW; same bits at every thread count; kernel, stride (default = kernel) and zero padding per dimension; padding counts in the divisor (`count_include_pad = true`), `ceil_mode = false`; forward, backward and CPU autograd|—|—|
|`conv2d` with dilation / groups, depthwise|`conv2d_grouped_*_sequential` and `*_parallel`, float32 NCHW: tasks of (image, group, tile of output pixels), each a dilated im2col of its tile and the single-threaded packed GEMM; stride-1 data gradient as the forward pass with the flipped weight; groups of at most 16 output channels a direct AVX2 kernel on padded phase planes (no im2col, no GEMM); `groups == C_in` (depthwise, any multiplier) AVX2 over padded planes split into stride phases (no im2col); forward, backward data and weight, CPU autograd; exactly the sequential bits at every thread count|—|—|
|`conv1d`|`conv2d` on `[N, C, 1, L]` views (every `conv2d` path, autograd through the views); stride, padding, dilation, groups|—|—|
|`conv_transpose1d`|`conv_transpose2d` on `[N,C,1,L]` views; stride, padding, output padding, dilation, groups, bias and CPU autograd; direct reference, finite differences and PyTorch forward/backward checks|—|—|
|`rnn_cell`, `lstm_cell`, `gru_cell`|CPU F32 batched cells composed from matmul and differentiable elementwise operations; PyTorch weight and gate layouts, optional input/recurrent biases; tanh RNN, input/forget/candidate/output LSTM, reset-after GRU; scalar references and every-argument gradient checks|—|—|
|`PrepackedMatrix`, `matmul(a, packed)`|CPU F32 inference API; immutable shared snapshot of a strided right-hand matrix, packing outside repeated calls; rejects gradient inputs; dense-layer weight reuse with allocated outputs|—|—|
|`matmul`, 2-5 rows|Direct AVX2/FMA for K <= 1024, N >= 16 and contiguous B rows; C held in registers, shared B loads, strided A and padded C, scalar/vector column tails; bandwidth-based parallel column split; deeper products retain packing after measured boundary regressions; [December 13 results](benchmarks/asja-ryzen9-5900x-2026-12-13.md)|—|—|
|`conv_transpose2d`|`conv2d_backward_data` of the matching convolution (plain or grouped kernels); stride, padding, output padding, dilation, groups, bias; CPU autograd for x, weight, bias|—|—|
|`adaptive_avg_pool2d`, `global_avg_pool2d`, `global_max_pool2d`|`*_sequential` and `*_parallel` (output rows, input rows or planes per task), float32 NCHW; PyTorch's adaptive bins, sums in double; global max with `max_pool2d`'s tie and NaN rules and indices; forward, backward, CPU autograd; exactly the sequential bits|—|—|
|`upsample_nearest2d`, `upsample_bilinear2d`|`*_sequential` and `*_parallel`, float32 NCHW, any output size or a scale factor; PyTorch's index rules (`align_corners` either way); nearest backward a gather in double, bilinear backward a scatter per plane; CPU autograd; exactly the sequential bits|—|—|
|`sum_of_squares`, `any`, `all`, `logsumexp`, `cumsum`, `norm`, `normalize`|`*_sequential` and `*_parallel` on a shared axis engine (8 interleaved lanes on a contiguous axis, 256 positions at a time on a strided one); whole tensor or any axis with `keepdim`; double accumulation; `any`/`all` on F32 or Bool giving Bool; backward kernels and CPU autograd for all but `any`/`all`; exactly the sequential bits unless an axis with few output chunks is split into fixed blocks (then the same bits at every thread count); see [CPU reductions, scans, norms and sorting](#cpu-reductions-scans-norms-and-sorting)|—|—|
|`sort`, `argsort`|`*_sequential` and `*_parallel` (lines across threads, or a parallel radix sort over fixed chunks for a few long lines), float32 any axis, I64 indices; stable both ways, NaN last ascending / first descending, -0 == +0; LSD radix sort on order-preserving keys (std::sort below 2048); identical output at every thread count; CPU autograd through the values|—|—|
|`segment_sum`, `unsorted_segment_sum` / `_max` / `_min` / `_prod`|`*_sequential` and `*_parallel` (rows grouped by a stable counting sort, each segment reduced in row order; few outputs: fixed row blocks merged in order), float32 data, I64 ids; TensorFlow's empty-segment values; double accumulation; forward, backward, CPU autograd|—|—|
|`einsum`|parsed equation lowered to `sum`, `permute` and `gemm_strided_batched` (pairwise, left to right; transposed operands read in place); implicit output; CPU autograd through einsums of the gradient|—|—|
|`pairwise_squared_distances`|one GEMM writing -2 x y^T, then one pass adding the squared norms and clamping at 0 (`pairwise_distance_finish_*`); 2-D or batched; CPU autograd|—|—|
|`softmax`, `log_softmax`|OpenMP over lines (one line per thread, so the same bits at every thread count), any axis; stable (max subtracted, double sums); fully masked lines give 0 / -inf; forward/backward and CPU autograd|—|—|
|`cross_entropy`|OpenMP, fused log-softmax + NLL per row with I64 labels, optional uniform label smoothing; AVX2 exponential in the forward pass; none/sum/mean; forward/backward and CPU autograd|—|—|
|`nll_loss`, `huber_loss`, `smooth_l1_loss`, `kl_div`|CPU sequential/parallel forward, F32 with I64 labels for NLL and deterministic none/sum/mean reductions. KL divergence uses an AVX2 logarithm for positive normal targets in probability mode|—|—|
|`accuracy`|CPU sequential/parallel forward using argmax on F32 logits, I64 equality and mean over the Bool mask|—|—|
|`mse_loss`, `binary_cross_entropy_with_logits`|OpenMP, none/sum/mean; BCE uses max(x,0) - xt + log1p(exp(-\|x\|)) and a cancellation-free gradient; forward/backward and CPU autograd for input and target|—|—|
|`attention`|naive: `gemm_strided_batched`, `where` with -inf, `softmax`, `gemm_strided_batched`; Bool mask and causal flag; fully masked queries give zeros; forward only|—|—|
|`sgd`, `adam`, `adamw`|OpenMP, F32, AVX2 kernels chosen at run time (bit-identical to the portable loop), one fused pass over parameter and state, in place (SGD with momentum and weight decay; Adam with bias correction and L2 decay; AdamW with decoupled decay); PyTorch's formulation; same bits at every thread count; no autograd (the step after backward)|—|—|
|`layer_norm`, `rms_norm`|OpenMP over lines (one line per thread; line sums in 8 float lanes combined in double), any number of trailing normalized dimensions, optional weight/bias; forward/backward and CPU autograd for input, weight and bias; weight/bias gradients added in 64 fixed blocks, so the same bits at every thread count|—|—|
|`batch_norm`|OpenMP over planes (`[N,C,...]`, NCHW) or row blocks (`[N,C]`); training (batch statistics, running mean/unbiased variance updated in place) and evaluation (running statistics); forward/backward and CPU autograd; per-channel sums added in a fixed order, so the same bits at every thread count|—|—|
|`split`|views (no kernel)|views|views|
|`transpose`, `permute`, `slice`, `expand`, `unsqueeze`, `squeeze`, `select`, `diagonal`, `view`|views (no kernel); `contiguous()` packs them, with a tiled kernel for 2D transposes|—|—|
|`as_strided`|a view (no kernel) with any shape, non-negative strides and storage offset, bounds-checked against the allocation; CPU autograd through `strided_add_*_sequential` / `_parallel` (each target written once, or for an overlapping view the rows of the last dimension listed per chunk of 16K targets with a stable counting sort and added in row-major order; same bits at every thread count); see [CPU shape and indexing ops of the 2026-12-01 plan](#cpu-shape-and-indexing-ops-of-the-2026-12-01-plan)|—|—|
|`gather_nd`, `scatter_nd`|`*_sequential` and `*_parallel`: index tuples (with `batch_dims` for `gather_nd`) turned into row numbers on the host while they are validated; `gather_nd` copies rows (long rows cut into 16K-float pieces), `scatter_nd` runs `index_put`'s kernel (rows grouped by target, the last write wins or all add up in tuple order); TensorFlow's `scatter_nd` into zeros as an overload; CPU autograd|—|—|
|`bitcast`|`*_sequential` and `*_parallel` byte copy between same-size dtypes (F32/I32, F16/BF16, I64, U8, Bool to U8); views packed first; not differentiable|—|—|
|`depth_to_space`, `space_to_depth`|`*_sequential` and `*_parallel`, float32 NCHW, one task per output row; DCR (ONNX, TensorFlow) and CRD (`pixel_shuffle` / `pixel_unshuffle`) channel orders; CPU autograd (each is the other's gradient)|—|—|
|`space_to_batch`, `batch_to_space`|`*_sequential` and `*_parallel`, TensorFlow's `space_to_batch_nd` / `batch_to_space_nd` on any number of blocked dimensions starting at `spatial_axis` (1: NHWC, 2: NCHW), with zero padding / crops; one task per output row, element blocks copied whole; CPU autograd|—|—|
|`reverse_sequence`|`*_sequential` and `*_parallel` (ONNX `ReverseSequence`, `tf.reverse_sequence`), any two distinct sequence and batch axes, I64 lengths; one task per (outer, first axis, middle) group; CPU autograd (its own inverse)|—|—|
|`unique`|`sort` (Asja's radix sort), then two `*_sequential` / `*_parallel` passes of the dynamic-size rule over the sorted values (run starts counted per fixed 64K block, then values, counts and the inverse indices written from the prefix-sum offsets); torch's rules (sorted, NaNs distinct and last, -0 == +0); not differentiable|—|—|

CUDA was tested on an RTX 3060; Metal is built and tested on an M3 Pro (`dot`, the elementwise ops
and `matmul` pass the device tests). The
older `axpy`/`matmul` code on the `prs::` API (CUDA, Metal, OpenCL) was removed in the restart and
exists only in git history.

## CPU elementwise behavior

For F32 division, `remainder(a, b)` follows the sign of the divisor for nonzero results, and
`fmod(a, b)` follows the sign of the dividend. For example, `remainder(-5, 2)` is 1 and
`fmod(-5, 2)` is -1. Exact zeros in both keep the dividend's sign. `floor_div(-5, 2)` is -3.
A zero divisor gives NaN for the remainder operations and ordinary IEEE division for
`floor_div`. `round` rounds halfway cases to even and preserves signed zeros.

`bucketize(values, boundaries)` uses a shared ascending 1-D boundary tensor.
`searchsorted(boundaries, values)` also accepts batches with the same leading dimensions.
Both return I64 insertion indices with the shape of `values`. `right=false` inserts before
duplicates, `right=true` after them, and a NaN value inserts at the end.

Comparisons, `where` and dtype casts provide forward execution only; of the activations,
`gelu`, `silu`, `leaky_relu`, `elu` and `softplus` record autograd through their `*_backward`
kernels (the last three since 2026-12-01). Public calls pack strided/expanded inputs and return
fresh contiguous outputs.

```cpp
leaky_relu(x);                 // negative slope 0.01; optional slope argument
gelu(x);                       // exact Gaussian CDF; gelu(x, true) uses tanh approximation
silu(x);                       // x * sigmoid(x)
elu(x, 1.5f);                  // alpha; negative branch uses alpha * expm1(x)
softplus(x, 2.0f, 15.0f);       // beta, linear threshold
```

Softplus requires positive finite beta and a finite threshold; it returns x when beta*x exceeds
the threshold. NaNs propagate. The backward kernels follow torch's derivatives exactly where they
are not smooth: `leaky_relu_backward` uses the slope at x = 0 and for NaN (`x > 0 ? 1 : slope`),
`elu_backward` uses `alpha * exp(x)` for x <= 0 (alpha at 0) and 1 for NaN, and
`softplus_backward` is `sigmoid(beta * x)`, or 1 above the threshold (NaN stays NaN). GELU and SiLU return -0 at negative infinity and positive infinity
at positive infinity. Stable formulas retain double intermediates where needed for negative tails.

Comparisons `eq`, `ne`, `lt`, `le`, `gt`, `ge` broadcast F32 inputs and produce Bool bytes 0/1.
`where(condition, x, y)` broadcasts a Bool condition and F32 values, treating any nonzero mask byte
as true and preserving the selected value's bits. Supply Bool masks with
`Tensor::from_host(bytes.data(), shape, DType::Bool)`; `from_vector<std::uint8_t>` creates U8 instead.
Read Bool storage with `copy_to_host` into a byte buffer. NaNs compare unequal, all ordered
comparisons involving NaNs are false, and signed zeros compare equal.

`cast(x, dtype)` supports all 16 pairs among F32, I32, F16 and BF16. Same-dtype copies preserve bits.
Floating outputs round to nearest, ties to even; F16/BF16 retain subnormals and overflow to infinity.
Floating-to-I32 truncates toward zero; NaN, infinity and out-of-range inputs become `INT32_MIN`.
Integer-to-floating conversions round directly, avoiding an intermediate rounded F32 value.
Read F16/BF16 bits into `std::uint16_t` buffers with `copy_to_host`, or cast to F32 for numerical values.
Bool, U8 and I64 casts and GPU cast kernels are unsupported.

Each CPU elementwise operation has an independent OpenMP cutoff in
`src/backends/cpu/ops/elementwise/parallel_cutoffs.hpp`, including separate GELU variants.
Defaults are 32,768 elements pending measurement; parallel execution requires `n > cutoff`.
Without OpenMP, execution stays serial. Benchmark controls and tuning guidance are in
[BENCHMARKING.md](BENCHMARKING.md#elementwise-parallel-cutoffs).

## CPU random generation and embeddings

Random factories return F32 CPU tensors and use an explicit seed and sample offset; there is no
global RNG state. Repeating the same call repeats its values. Continue a stream by adding the
previous output's element count to the offset, including for `normal` and partial Philox blocks.
Changing the CPU thread count does not change values within a build. Normal uses Box-Muller;
transcendental rounding can vary between platforms.

```cpp
auto weights = normal({100, 32}, 0.0f, 0.02f, 42); // shape, mean, stddev, seed
auto labels = Tensor::from_vector(std::vector<std::int64_t>{2, 0, 2}, {3});
auto encoded = one_hot(labels, 100);                // I64 [3, 100]
weights.set_requires_grad();
auto vectors = embedding(weights, labels);         // F32 [3, 32]
auto dropped = dropout(vectors, 0.1f, true, 42);    // output + saved Bool mask
sum(dropped.output).backward();                    // gradients accumulate into weight row 2 twice
```

`uniform` requires finite ordered bounds and returns values in `[low, high)` (equal bounds give
a constant). `normal` accepts finite mean and nonnegative finite standard deviation. `bernoulli`
returns F32 zeros and ones with a finite probability in `[0, 1]`.

Dropout uses inverted scaling in training, copies its input in evaluation, and returns zero at
training probability one. Backward uses the saved mask with the same probability and mode.
Embedding accepts arbitrary-rank I64 indices, appends the table's feature width, and sums
duplicate-index gradients in input order at every thread count. Both ops integrate with CPU F32
autograd; their explicit backward calls also work without recording a graph. Views are packed
before dispatch. Index validation rejects negative and out-of-range IDs, including for empty
feature dimensions. GPU kernels are still pending; general `gather` / `index_select` backward exists
now (see below).

## CPU shape, indexing and scatter ops

The functions of the 2026-11-20 plan for shape, indexing and training. Declared in
`include/mensurflow/ops/movement.hpp` (copies and the gather gradients), `indexing.hpp` (writes,
masks, `arange`, `hardmax`), `random.hpp` (`randperm`, initialization), `optimizers.hpp`
(`clip_grad_norm`), `normalization.hpp` (`group_norm`, `instance_norm`) and `tensor.hpp` (the
`squeeze`, `select`, `diagonal` views). Kernels in `src/backends/cpu/ops/movement/shape.cpp`,
`src/backends/cpu/ops/indexing/scatter.cpp`, `random/random.cpp`, `optimizer.cpp` and
`normalization.cpp`. Each kernel has a `*_sequential` and a `*_parallel` version built on
`parallel_for`, running the same loop body; the parallel one hands disjoint targets to different
threads, so both give the same bits at every thread count (tested at 1, 2, 3 and all threads, and in
the benchmark before every timed row).

```cpp
auto steps = arange(0.0, 10.0, 2.0);                      // [0, 2, 4, 6, 8]
auto padded = pad(image, {1, 1, 1, 1}, PadMode::Reflect); // mirror without repeating the edge
auto causal = tril(Tensor::ones({T, T}));                 // lower triangle, diagonal 0
auto summed = scatter_reduce(x, 1, index, src, ScatterReduction::Mean, /*include_self=*/false);
auto cache2 = index_put(cache, {heads, position}, kv);    // cache[heads, position] = kv
auto picked = masked_select(x, x_gt_zero);                // 1-D, size known after a counting pass
auto order = randperm(n, /*seed=*/42);                    // the same permutation at any thread count
float norm = clip_grad_norm(parameters, 1.0f);            // total before clipping
```

* **Dynamic output size** (`masked_select`, `nonzero`, also the count in `masked_scatter`): two
  passes. The first counts the selected elements in fixed blocks of 65536 elements and writes the
  prefix sums of the counts; the host reads the total, allocates exactly that output, and the second
  pass writes each block from its offset. Nothing is allocated for the worst case, no atomics are
  used, and the order is row-major. On a GPU the total would be one read back between the passes.
* **Several writes to one element**: applied in a defined order, so results never depend on the
  thread count. `scatter` and `index_put` without `accumulate`: the last write in row-major index
  order wins (torch leaves this undefined). Sums (`scatter_reduce`, `index_put` with `accumulate`,
  the gather gradients) add in that order, in float32, which is also the order of the naive
  references in `tests/reference/shape_indexing.hpp`, so the tests compare them bit for bit.
* **Indices** are I64 and must lie in `[0, size)` (negative ones are rejected, as in `gather`);
  validation runs on the host before any kernel. An index tensor may be smaller than the tensor it
  addresses in the other dimensions (`scatter`, `gather_backward`), as in torch.
* **`scatter_reduce`**: `sum`, `prod`, `mean`, `amax`, `amin` and `include_self`, matching torch,
  including `mean` without self (the contributions alone) and NaN propagation in `amax` / `amin`.
  The `amax` / `amin` gradient is split evenly between the contributions equal to the result, as
  torch does; `prod` is not differentiable and throws `invalid_argument` when a gradient is needed.
* **Gradients of writes**: the overwritten elements of x get zero; src / values / source get the
  gradient read through the same positions. For duplicate targets without accumulation every
  duplicate receives the gradient, as in torch.
* **Padding**: `pad(x, padding, PadMode::Reflect | Replicate)` pads any dimension (torch only the
  last one to three in these modes); reflect needs each amount smaller than its dimension.
* **Views**: `squeeze` (of a dimension that is not 1 leaves it, as torch), `select`, `diagonal`
  (offset, any two dimensions, appended last) cost O(rank) and record autograd; their gradients and
  the `slice` gradient are written by the strided-view kernel instead of host loops.
* **`randperm`**: a 64-bit Philox key per index (index i reads half of stream block i / 2) with the
  index as the tie-break, sorted; not torch's stream, but uniform (tested on all 24 permutations of 4
  and every value-position pair of 10) and seeded like the other random factories.
* **Initialization**: `fans` and `calculate_gain` follow `torch.nn.init`; `xavier_*` and
  `kaiming_*` are `uniform` / `normal` with that scale (bit for bit the same as calling them with
  torch's bound, which the tests check).
* **`clip_grad_norm`**: torch's `clip_grad_norm_` (norm of the per-tensor norms, coefficient
  `max_norm / (total + 1e-6)`, NaN propagates, `error_if_nonfinite`). A gradient is scaled in place
  when no other tensor refers to its memory, else replaced by a scaled copy: `add` hands one gradient
  tensor to both inputs, and scaling it in place would scale both twice.
* **`group_norm` / `instance_norm`**: torch's formulas (biased variance per group; per-channel
  affine), forward, backward and autograd for x, weight and bias; checked against a double reference
  written from the definitions, finite differences and torch's own values.
* **Tests**: `tests/ops/shape_ops_test.cpp` (week 1), `tests/ops/scatter_masked_test.cpp` and
  `tests/ops/training_ops_test.cpp` (week 2), with naive references in
  `tests/reference/shape_indexing.hpp` and PyTorch 2.15 known answers in
  `tests/reference/shape_indexing_torch.hpp` (written by `shape_indexing_torch.py`).
* **Benchmark**: `shape_indexing_benchmark` (sequential and parallel through the public API) and
  `benchmarks/reference/shape_indexing.py` (torch, same shapes and inputs); results in
  [vgastan-ryzen5-5500-2026-11-29.md](benchmarks/vgastan-ryzen5-5500-2026-11-29.md).

## CPU shape and indexing ops of the 2026-12-01 plan

Vedad's functions of the 2026-12-01 plan. Declared in `include/mensurflow/ops/indexing.hpp`
(`gather_nd`, `scatter_nd`, `unique`), `movement.hpp` (`depth_to_space`, `space_to_depth`,
`space_to_batch`, `batch_to_space`, `reverse_sequence`, `bitcast`), `elementwise.hpp`
(`leaky_relu_backward`, `elu_backward`, `softplus_backward`) and `tensor.hpp`
(`Tensor::as_strided`). Kernels in `src/backends/cpu/ops/indexing/scatter.cpp` (`gather_rows`,
`strided_add`, `count_unique`, `unique`), `movement/shape.cpp` (the block moves,
`reverse_sequence`, `copy_bytes`) and `elementwise/elementwise.cpp` (the activation derivatives).
Every new kernel except the activation derivatives (which use the elementwise template's OpenMP loop,
like `gelu_backward`) has a `*_sequential` and a `*_parallel` version on `parallel_for`; each output
element is written by one task, so both give the same bits at every thread count. New OpIds sit in
one block at the end of `OpId`; the CPU adapters are a new block in `backend.cpp`. The segment
reductions of the same plan were already on `main` from the 2026-11-20 work (Asja's
`20b9c2e`).

```cpp
auto rows = gather_nd(table, ids);                          // ids [..., k]: table[ids[..., 0], ...]
auto added = scatter_nd(x, ids, updates, /*accumulate=*/true);
auto windows = x.as_strided({n - 2, 3}, {1, 1});            // overlapping sliding windows, a view
auto bits = bitcast(x, DType::I32);                         // -0.0f -> 0x80000000
auto big = depth_to_space(x, 2, DepthToSpaceMode::CRD);     // torch.pixel_shuffle
auto atrous = space_to_batch(x, {2, 2}, {}, /*spatial_axis=*/2); // NCHW
auto backwards = reverse_sequence(batch, lengths, /*seq_axis=*/0, /*batch_axis=*/1);
auto [values, inverse, counts] = unique(labels);           // sorted, as torch.unique
```

* **Index tuples** (`gather_nd`, `scatter_nd`): the host turns each tuple into the number of the
  row it addresses in x seen as `[indexed (and batch) dimensions, rest]` while it validates the
  indices (I64, in range, no negatives, as everywhere in the library); the kernels then move whole
  rows. `gather_nd` follows ONNX `GatherND` / `tf.gather_nd` with `batch_dims`; `scatter_nd`
  follows ONNX `ScatterND` (reduction none or add) / `tf.tensor_scatter_nd_update` / `_add`, and
  the overload without x is `tf.scatter_nd` (zeros, duplicates added). Repeated tuples use
  `index_put`'s rule (it runs `index_put`'s kernel): the last write wins, or the updates add up in
  row-major tuple order. Gradients: `gather_nd`'s is a scatter-add of the same rows; `scatter_nd`
  gives x the gradient with the overwritten slices zeroed (unchanged with accumulation) and each
  update the gradient gathered at its tuple.
* **`as_strided`** is a view, like torch's: any shape, strides >= 0, and a storage offset in
  elements of the allocation (default: where the tensor starts). The view must stay inside the
  allocation; its elements may repeat. Its gradient goes back through `strided_add`: zeros, then the
  view's gradient added at every position it reads, in row-major order of the view. A view that
  does not overlap itself (each stride beyond the reach of the smaller ones) writes each target
  once; for an overlapping one a stable counting sort lists, per chunk of 16K targets, the rows of
  the last dimension that touch it, and each chunk adds those rows' elements in row order (a
  contiguous loop for stride 1), so a target still adds in row-major order and the bits do not
  depend on the thread count. The gradient
  covers both layouts in the allocation and is read back through x's own strides, so x may itself
  be a strided view: view positions that are not elements of x give it nothing. An x whose own
  elements overlap (an expanded view) cannot take a gradient (`invalid_argument`).
* **`bitcast`** copies bytes between dtypes of the same size: F32 and I32, F16 and BF16, I64, U8,
  and Bool to U8 (not the other way: a byte other than 0 or 1 is not a Bool). The result is a new
  tensor, as `tf.bitcast` (torch's `view(dtype)` shares memory); views are packed first. Not
  differentiable.
* **`depth_to_space` / `space_to_depth`** (NCHW): DCR order (ONNX's default, TensorFlow), where
  input channel `(p * b + q) * C + k` holds block position (p, q) of output channel k, and CRD
  (`torch.nn.functional.pixel_shuffle` / `pixel_unshuffle`), channel `k * b * b + p * b + q`. The
  tests check both against ONNX's reshape-permute definitions and torch.
* **`space_to_batch` / `batch_to_space`**: TensorFlow's `space_to_batch_nd` / `batch_to_space_nd`
  on the m blocked dimensions that start at `spatial_axis` (1 is TensorFlow's NHWC layout; 2 is
  NCHW, for the dilated-convolution trick with this library's `conv2d`). Batch entry `o * B + s`
  holds block offset o (row-major over the m offsets) of sample s; paddings and crops are
  (before, after) pairs in dimension order (`pad` lists them from the last dimension).
  `batch_to_space(space_to_batch(x, b, p), b, p)` is x, and each op's gradient is the other one.
* **`reverse_sequence`**: ONNX `ReverseSequence` / `tf.reverse_sequence` with any two distinct
  axes (default `seq_axis = 0`, `batch_axis = 1`, ONNX's time-major layout). Lengths are I64, one
  per batch entry, in `[0, sequence length]`; 0 copies the entry. It is its own gradient.
* **`unique`**: torch's `unique(sorted=True, return_inverse=True, return_counts=True)` on float32
  (flattened). It sorts with `sort` (stable LSD radix, NaN last, -0 == +0) and then follows the
  dynamic-size rule of `masked_select`: a counting pass writes the number of run starts per fixed
  block of 65536 sorted values and their prefix sums, the host allocates exactly that many outputs,
  and the writing pass fills values, counts and the inverse indices from each block's offset (the
  inverse is a scatter through the sort permutation, one write per element). -0 and +0 are one
  value (the first in input order keeps its bits, as torch); every NaN is a value of its own.
* **Activation derivatives**: torch's at the kinks and for NaN (see
  [CPU elementwise behavior](#cpu-elementwise-behavior)); the autograd nodes call the same kernels
  as the explicit `*_backward` functions, so both give the same bits. `elu_backward` and
  `softplus_backward` use the AVX2 exponential of `simd_exp.hpp` when the CPU has it and its scalar
  twin (the same operations) for the tail and elsewhere, over fixed blocks, so the bits do not depend
  on the thread count; softplus compares x with a float limit found once per call that is exactly
  the forward pass's double test `beta * x > threshold`.
* **Performance follow-ups from the 2026-11-29 comparison**: `slice_scatter` with a step writes each
  row of the last dimension with a strided loop from an odometer offset (it divided per element);
  `sum_to_shape` sums a summed innermost dimension in eight independent double lanes (one double
  accumulator was a chain of dependent adds); `group_norm` (and its backward) gets a line's mean and
  variance in one pass from sums of `x - x[0]` and its square, so the forward pass reads each line
  twice instead of three times. The caching allocator for `CpuBuffer` is written up as a proposal
  in [Vedad's worklog of 2026-12-05](worklog/vedad-05-12-2026.md), not implemented (shared code).
* **Tests**: `tests/ops/shape_nd_test.cpp` (naive references in `tests/reference/shape_nd.hpp`
  written from the ONNX / TensorFlow definitions, bit for bit at 1, 2, 3 and all threads, the
  sequential kernels directly, exact adjoints for the gradients, PyTorch 2.15 answers in
  `tests/reference/shape_nd_torch.hpp` written by `shape_nd_torch.py`, and the documented examples
  of TensorFlow and ONNX for the ops torch lacks); the activation derivatives in
  `tests/core/autograd_test.cpp`.
* **Benchmark**: `shape_nd_benchmark` (sequential and parallel through the public API) and
  `benchmarks/reference/shape_nd.py` (torch, same shapes and inputs); results in
  [vgastan-ryzen5-5500-2026-12-05.md](benchmarks/vgastan-ryzen5-5500-2026-12-05.md).

## Autograd graph execution

`backward()` runs the graph in topological order (`src/core/autograd.cpp`): an iterative depth-first
search from the output lists every pending node so that each comes before the nodes of its inputs,
and each node runs once, with the sum of every gradient it received. An intermediate tensor used by
several later ops (a residual connection, `x * x`) therefore passes its full gradient upstream;
before 2026-11-20 a node ran as soon as its first gradient arrived, so such a tensor passed only that
first gradient on (`exp(x)` used twice got half its gradient), and the recursion overflowed the stack
on a chain of 20000 ops. Both are covered by `tests/core/autograd_test.cpp`, which fails on the old
code. A graph is still used once (its nodes are released by the pass), and leaves accumulate across
passes as before.

## CPU convolution and pooling

Declared in `include/mensurflow/ops/conv.hpp`, kernels in `src/backends/cpu/ops/conv/`. Float32,
CPU, sequential (`*_sequential`) and parallel (`*_parallel`, strategies in the table above) kernels. Inputs may be views; they are
packed before the kernel runs.

**`conv2d(x, weight, bias, stride, padding, dilation, groups)`**

* Layout NCHW: `x[N, C_in, H, W]`, `weight[C_out, C_in, kH, kW]`, optional `bias[C_out]` (a
  pointer, `nullptr` for none), output `[N, C_out, H_out, W_out]`.
* `stride = {stride_h, stride_w}` (each at least 1, default `{1, 1}`) and zero
  `padding = {pad_h, pad_w}` (each at least 0, default `{0, 0}`), separately per dimension and
  added on both sides.
* `H_out = floor((H + 2 * pad_h - kH) / stride_h) + 1`, `W_out` likewise. A kernel larger than the
  padded input (output size below 1) and a kernel dimension of 0 are rejected.
* `dilation = {dilation_h, dilation_w}` (at least 1) spreads the taps:
  `H_out = floor((H + 2 * pad_h - dilation_h * (kH - 1) - 1) / stride_h) + 1`. `groups` (at least
  1) must divide `C_in` and `C_out`; the weight is then `[C_out, C_in / groups, kH, kW]`. Dilation
  1 and groups 1 run the tuned kernels below; anything else runs `conv2d_grouped_*`
  (`src/backends/cpu/ops/conv/conv2d_grouped.cpp`). Forward: tasks of (image, group, tile of up
  to 512 output pixels), each a dilated im2col of its tile and the single-threaded packed GEMM;
  data gradient with stride 1: the same forward on the gradient with the flipped, transposed weight
  (other strides: GEMM then col2im per (image, group)); weight gradient: per-image GEMMs summed in
  order. Small groups (at most 16 output channels per group, ResNeXt's 8-channel groups): a direct
  AVX2 kernel on the group's padded phase planes (4 output channels x 16 positions in registers per
  input channel and tap), no im2col and no GEMM; weight gradient as blocked dot products. Depthwise
  (`groups == C_in`, any channel multiplier): the padded plane is split into stride phase planes
  so every tap reads one contiguous run; the forward sums the taps of 8 outputs in a register, the
  weight gradient keeps one accumulator per tap, the data gradient is the forward's adjoint. The
  compute-bound kernels run on at most one pinned thread per physical core. The sequential
  kernels walk the same tasks in the same order, so the parallel ones give exactly the sequential
  bits at every thread count. `conv2d_backward_data` and
  `conv2d_backward_weight` have overloads taking dilation and groups.
* Cross-correlation (the kernel is not flipped), as in PyTorch.
* Computed with im2col and the existing packed GEMM, one image at a time; the strided GEMM entry
  point reads the transposed operands of the backward pass in place, without copies. Float32
  accumulation, so results differ from a direct loop in the last bits.
* Backward: `conv2d_backward_data` (weight^T times the output gradient, then col2im; overlapping
  windows add up), `conv2d_backward_weight` (output gradient times the im2col matrix transposed,
  summed over the batch) and `conv2d_backward_bias` (sum over batch and space, in double). The
  forward op records autograd for `x`, `weight` and `bias` with these functions.
* Empty batch or `C_out = 0` gives an empty output (and zero weight and bias gradients);
  `C_in = 0` gives the bias, or zeros.
* Tested against a direct-loop double reference (`tests/reference/conv.hpp`) and with central
  finite differences for all three gradients (`tests/ops/conv2d_test.cpp`).

**`conv1d(x, weight, bias, stride, padding, dilation, groups)`**: `x[N, C_in, L]`,
`weight[C_out, C_in / groups, K]`, computed as `conv2d` on the views `[N, C_in, 1, L]` and
`[C_out, C_in / groups, 1, K]`, so it has every `conv2d` path and autograd through the views.

**`conv_transpose2d(x, weight, bias, stride, padding, output_padding, dilation, groups)`**:
`x[N, C_in, H, W]`, `weight[C_in, C_out / groups, kH, kW]` (PyTorch's layout), output
`H_out = (H - 1) * stride_h - 2 * pad_h + dilation_h * (kH - 1) + output_padding_h + 1`. Computed
as `conv2d_backward_data` of the convolution from the output's shape to `x`'s shape (the same
weight). `output_padding` must be below the stride (PyTorch also allows below the dilation; that is
rejected here). Autograd: `x` gets `conv2d(grad, weight)`, `weight` gets
`conv2d_backward_weight(x, grad)`, `bias` the summed gradient.

**Adaptive and global pooling.** `adaptive_avg_pool2d(x, {out_h, out_w})` uses PyTorch's bins
(row `oh` averages rows `[floor(oh * H / out_h), ceil((oh + 1) * H / out_h))`, which overlap when
`H` is not a multiple), sums in double; backward gathers per input row (the row bins summed per
output column, then the column bins per cell), or, when the bins tile the input exactly (global
pooling included), writes each bin's share straight into its cells. `global_avg_pool2d(x)` is the `{1, 1}` case. `global_max_pool2d(x)` returns `[N, C, 1, 1]`
values and indices with `max_pool2d`'s rules. Kernels in `adaptive_pool.cpp`; parallel over output
rows, input rows or planes, exactly the sequential bits.

**Upsampling.** `upsample_nearest2d(x, {out_h, out_w})` (or a scale factor): output row `oh` reads
row `min(floor(oh * H / out_h), H - 1)` with a float scale, as PyTorch's `mode="nearest"`.
`upsample_bilinear2d(x, size, align_corners)`: PyTorch's source coordinates (`(oh + 0.5) * H /
out_h - 0.5` clamped at 0, or `oh * (H - 1) / (out_h - 1)` with `align_corners`), weights in float.
Backward: nearest gathers (in double) per input cell; bilinear scatters the four weights in output
order, one task per plane. Kernels in `upsample.cpp`; exactly the sequential bits in parallel.

**Pooling, shared conventions**

* NCHW input `[N, C, H, W]` with `H, W >= 1`; each channel is pooled on its own; output
  `[N, C, H_out, W_out]`.
* `kernel_size = {kH, kW}` (at least 1); `stride` at least 1 per dimension, or `{0, 0}` (the
  default) for `stride = kernel_size`; zero `padding` with `0 <= pad <= kernel / 2` per dimension
  (PyTorch's rule), so every window holds at least one input cell.
* `H_out = floor((H + 2 * pad_h - kH) / stride_h) + 1` (`ceil_mode = false`); an output size below
  1 is rejected. Dilation is always 1.

**`max_pool2d(x, kernel_size, stride, padding)`** returns `{output, indices}`.

* `indices` are I64 with the output's shape: the position `ih * W + iw` of the chosen cell within
  its own `[H, W]` plane, as in PyTorch.
* Padded cells are never chosen (an all-negative input stays negative next to the padding).
* Ties go to the first cell of the window in row-major order.
* NaN as in `argmax` and `max`: a NaN beats every number, including `+inf`; the first NaN of the
  window is chosen and the output is NaN.
* `max_pool2d_backward(grad_output, indices, input_shape)` adds each output gradient to the cell
  its index names; a cell chosen by several overlapping windows gets the sum. Indices are checked
  to lie in `[0, H * W)`. Autograd keeps a private copy of the indices, so changing the returned
  ones does not move the gradient.
* Tests: `tests/ops/max_pool2d_test.cpp` against `tests/reference/pooling.hpp`, including the tie,
  padding and NaN rules, overlapping windows and a finite-difference check on inputs whose values
  are 0.1 apart (so a small step cannot change which cell wins).

**`avg_pool2d(x, kernel_size, stride, padding)`**

* The sum of each window's input cells (accumulated in double) divided by `kH * kW`.
* Padded cells count in the divisor as zeros, matching PyTorch's default
  `count_include_pad = true`: a 3 x 3 window with padding 1 over all-ones gives 4/9 in a corner.
  `count_include_pad = false` and `divisor_override` are not offered.
* `ceil_mode = false`, so no window reaches past the padding and the divisor is always `kH * kW`.
* NaN and infinities propagate to every window that contains them.
* `avg_pool2d_backward(grad_output, input_shape, kernel_size, stride, padding)` divides each output
  gradient by `kH * kW` and adds it to every input cell of the window; padding takes no gradient.
* Tests: `tests/ops/avg_pool2d_test.cpp` against `tests/reference/pooling.hpp`, including the
  divisor convention and a finite-difference check.

## CPU reductions, scans, norms and sorting

Declared in `include/mensurflow/ops/reduction.hpp`, `sort.hpp`, `segment.hpp` and `linalg.hpp`;
kernels in `src/backends/cpu/ops/reduction/` (`axis_reductions.cpp` with the shared loops in
`axis_engine.hpp`, `sort.cpp`, `segment.cpp`), registered in
`src/backends/cpu/register_reduction_conv.cpp`. Float32 (plus Bool for `any`/`all`), CPU, a
`*_sequential` and a `*_parallel` kernel each.

* **Layout.** A contiguous tensor reduced along one axis is `[outer, width, inner]`. A contiguous
  line runs as 8 interleaved lanes merged in order (the update vectorizes); a strided axis updates
  up to 256 neighbouring outputs per pass. Whole-tensor versions flatten to one axis.
* **Determinism.** The work is a list of items, one line and a chunk of up to 256 positions each.
  The parallel kernels split the items (exactly the sequential bits) unless there are fewer than 32
  items and the axis holds at least two blocks of about 32768 elements (`splits_axis`): then every
  item is cut into fixed blocks of rows merged in order, which can differ from the sequential
  result in the last bits but is the same at every thread count. The max norm, `any`, `all`,
  sorting and every elementwise backward pass are always exact.
* **`sum_of_squares`, `norm`.** Double accumulation; `norm` for any `p > 0` (`p = 1` and `2` have
  their own loops, others use `pow`) and `p = inf`. With AVX2 (chosen at run time, the same way in
  both kernels) `p = 1`, `p = 2` and `sum_of_squares` widen 4 floats at a time to double: 16 double
  lanes on a contiguous axis, 4 positions per vector on a strided one. Gradient: `sign(x) |x|^(p-1) / norm^(p-1)`, 0
  at 0; for `p = inf` shared equally among the elements that reach the maximum.
* **`logsumexp`.** Two passes per block, the maximum then `exp(x - max)` (float partial sums of
  1024 terms added in double). With AVX2 both passes are vectorized; `exp` is our own
  (`src/backends/cpu/ops/simd_exp.hpp`: Cephes' polynomial, within 2 ulp of `std::exp`, with a
  bit-exact scalar twin for tails), also used by the backward pass; blocks of a split axis merge with the rescaling
  formula. `-inf` lines give `-inf`, `+inf` gives `+inf`, NaN gives NaN. Gradient
  `grad * softmax(x)`.
* **`cumsum`.** Inclusive, in double, `reverse` for suffix sums (its own gradient). A contiguous
  line runs eight elements at a time (their own prefix sums, then the carry: one dependent add per
  eight elements). A split axis: block sums first, then each block scanned from its offset.
* **`normalize`.** `x / max(norm_p(x), eps)` along the axis (`F.normalize`); gradient
  `g / s - (sum g x) / s^2 * d norm / dx` above `eps`, `g / eps` below.
* **`sort`, `argsort`.** Stable both ways; ascending puts NaN last, descending first; -0 equals +0.
  Floats map to unsigned keys in that order, packed as `key << 32 | position`; lines of at least
  2048 run an LSD radix sort on the key half (three passes of 11, 11 and 10 bits, histograms from
  one read, passes skipped when all keys share a digit), shorter ones `std::sort` on the words. A single long line with few lines in total runs a parallel radix sort over
  fixed 65536-element chunks. A stable sort has one result, so every path gives identical output.
  Values are gathered through the indices and keep their bits. Gradient: a scatter through the
  indices.
* **Segment reductions.** `data[rows, ...]`, I64 `segment_ids[rows]` → `[segments, ...]`;
  TensorFlow's empty-segment values (0, 1, lowest, largest); ids out of range are rejected. The
  parallel kernel groups rows by segment with a stable counting sort and reduces each (segment,
  256-column chunk) in row order, exactly the sequential loop's order. With few outputs and many
  rows (`segment_splits_rows`) it reduces fixed blocks of rows instead and merges them in order
  (max and min still exact; sum and prod the same at every thread count). Gradients: sum gathers
  the segment's gradient per row; max/min share it among ties; prod uses prefix and suffix
  products (zeros handled without division).
* **`einsum`.** Parsed letters, implicit output in alphabetical order; letters in one operand only
  are summed first; each pair (left to right) becomes one `gemm_strided_batched` with batch / M /
  K / N letters (an operand already laid out as `[batch, K, M]` or `[batch, N, K]` is read
  transposed in place, not copied). Autograd: each operand's gradient is an einsum of the output
  gradient with the others, broadcast over the letters only it has.
* **`pairwise_squared_distances`.** `|x|^2 + |y|^2 - 2 x y^T`: one GEMM writes `-2 x y^T`, one pass
  adds the norms and clamps at 0; gradient masked where the clamp acted.
* Tests: `axis_reductions_test`, `sort_test`, `segment_test`, `einsum_test` against double
  references in `tests/reference/`; benchmarks: `axis_ops_benchmark`
  (PyTorch side: `benchmarks/reference/axis_ops.py`).

## CPU variance and standard deviation

Declared in `include/mensurflow/ops/reduction.hpp`, kernels in
`src/backends/cpu/ops/reduction/`. Float32, CPU, sequential kernels only so far.

**`var(x, axis, keepdim = false, correction = 1)`**

* Along any one axis (negative counts from the end); `keepdim` keeps it as a size-one dimension.
  There is no whole-tensor overload yet; reshape to 1-D for that.
* `var = sum((x - mean)^2) / (count - correction)`, `count` the size of the axis. `correction = 1`
  (the default, as in PyTorch) is the unbiased sample variance, `correction = 0` the population
  variance; negative values are rejected.
* **`count - correction <= 0` gives NaN**: one element with the default correction, a correction at
  or above the count, and any empty axis (even with `correction = 0`). The gradient is NaN there
  too. (PyTorch gives NaN or inf here depending on the case; we always give NaN.)
* One pass with Welford's update, mean and M2 in double, so a large mean with a small spread keeps
  its precision: on `1e8 + 8 * {0, 1, 2, 3}` (1000 values) the naive `sum(x^2) - n * mean^2` in
  double is off by 0.16% and in float32 is meaningless, while Welford matches the exact 80.08 to
  float precision (`test_var_large_mean`).
* A NaN or infinity among the reduced elements gives NaN; a constant row gives exactly 0.
* `var_backward(grad_output, x, axis, keepdim, correction)` = `grad * 2 * (x - mean) /
  (count - correction)`, with the mean recomputed by the same Welford pass. The forward op records
  autograd with it.
* Tests: `tests/ops/var_std_test.cpp` against a two-pass double reference
  (`tests/reference/reduction.hpp`) for every axis, `keepdim` and `correction` in {0, 1, 2}, plus
  finite differences, views, empty shapes and errors.

**`std(x, axis, keepdim = false, correction = 1)`**

* `sqrt(var(x, axis, keepdim, correction))` (the root taken in double), with all of `var`'s
  conventions: default `correction = 1`, NaN when `count - correction <= 0`, Welford in one pass.
* `std_backward(grad_output, x, axis, keepdim, correction)` =
  `grad * (x - mean) / ((count - correction) * std)`. Where `std` is 0 (all elements equal) the
  gradient is 0, as in PyTorch, not 0 / 0; NaN where `count - correction <= 0` or the row holds a
  NaN. The forward op records autograd with it.
* Called as `mensurflow::std(...)` (qualified; inside the library's namespace `std::` still means
  the standard library, since lookup before `::` ignores functions).
* Same test file; the finite-difference check uses a smaller step because `std` is not quadratic.

## CPU softmax, losses and attention

```cpp
softmax(x);                          // last axis; softmax(x, 0) for another axis
log_softmax(x);                      // (x - max) - log(sum(exp(x - max)))
cross_entropy(logits, labels);       // logits [N, C] F32, labels [N] I64; mean over N
cross_entropy(logits, labels, Reduction::None);   // [N] losses
mse_loss(prediction, target);        // same shapes, no broadcasting
binary_cross_entropy_with_logits(x, t, Reduction::Sum);
attention(q, k, v, &mask, /*causal=*/true);       // softmax(q k^T / sqrt(D) masked) v
```

Softmax and log-softmax subtract each line's maximum and sum in double, so logits of +-1000 are
exact. A line that is entirely -inf (every position masked) gives zeros from softmax and -inf from
log-softmax rather than NaN; a NaN anywhere in a line makes the whole line NaN. One line is one
thread's work, so the result does not depend on the thread count.

Losses take `Reduction::None`, `Sum` or `Mean` (default). Mean of an empty input is NaN, as in
PyTorch; Sum is 0. Reduced losses sum fixed 16,384-element chunks in parallel and then the chunk
sums in order, so they are bit-identical at every thread count. Labels are checked on the host
before the kernel runs (0 <= label < C). The binary cross-entropy gradient is computed as
(1 - t) - e/(1+e) or e/(1+e) - t with e = exp(-|x|), which keeps sigmoid(x) - t exact where it is
tiny (PyTorch rounds sigmoid(30) - 1 to 0; this gives -9.36e-14).

Label smoothing mixes the one-hot target with the uniform distribution across all classes.
Use `cross_entropy(logits, labels, Reduction::Mean, 0.1f)` to apply 10% smoothing in forward and
backward. `accuracy` gives the fraction of correct predictions using argmax's first-index tie
rule. It returns NaN for an empty batch.

`attention` is the naive algorithm built from `gemm_strided_batched`, `where` and `softmax`: it
materializes the [..., Lq, Lk] scores. Masks are Bool tensors that broadcast to the scores (true
keeps a position); `causal` is top-left aligned like PyTorch's `is_causal`. It is not differentiable
yet because `gemm_strided_batched` has no backward.

## P0 — Minimum useful dense inference library

This is the first implementation target: linear regression, logistic regression,
and small fully connected networks with externally supplied weights.

### Elementwise arithmetic

* \[x] `add(a, b)` — addition, including scalar broadcasting.
* \[x] `sub(a, b)` — subtraction.
* \[x] `mul(a, b)` — elementwise multiplication, not matrix multiplication.
* \[x] `div(a, b)` — elementwise division.
* \[x] `neg(x)` — negation (CPU, float32).
* \[x] `axpy(alpha, x, y)` — fused float32 `alpha\*x + y`, with broadcasting (CPU).
* \[x] `bias\_add(x, b)` — add a compact `\[features]` bias to `\[batch, features]` (CPU, float32).

### Linear algebra

* \[x] `dot(x, y)` — vector dot product.
* \[x] `matvec(A, x)` — matrix–vector multiplication (CPU, float32).
* \[x] `gemv` — matrix–vector multiply with alpha/beta scaling and transpose support.
* \[x] `matmul(A, B)` / GEMM — `\[M,K] × \[K,N] → \[M,N]`, including CPU backward.
* \[x] `gemm` — separate CPU API with `alpha`, `beta`, and transpose flags.
* \[x] `copy` — contiguous out-of-place tensor copy.

GEMM is the most important performance kernel for dense ML. Start with a simple
CPU reference, then blocked/parallel CPU and tiled GPU implementations. Test
rectangular matrices and dimensions not divisible by tile sizes.

### Reductions and activations

* \[x] `sum(x)` — full-tensor summation; an empty tensor returns zero (CPU, float32).
* \[x] `mean(x)` — full-tensor average; empty tensors are invalid (CPU, float32).
* \[x] `max(x)` — full-tensor maximum; empty tensors are invalid and NaNs propagate (CPU, float32).
* \[x] `min(x)` and `prod(x)` — full-tensor minimum/product reductions.
* \[x] `relu(x)` — negative values become +0; NaNs and signed zeros are preserved (CPU and CUDA, float32).
* \[x] `sigmoid(x)` — stable logistic function (CPU, float32).
* \[x] `softmax(x, axis)` — normalized exponentials along any axis, stable; forward and backward
(CPU, float32).
* \[x] `mse_loss`, `log_softmax`, and index-target `cross_entropy` — see Losses and evaluation below.

### Tensor plumbing

These are necessary API/runtime operations, even when they do not launch kernels.

* \[x] `constant`, `empty`, `zeros`, `ones`, `full`, `eye`, and `\*\_like`
variants — construct tensors. `f16` and `bf16` value construction remain unsupported.
* \[x] `shape`, `size`, and `rank` — metadata queries. `identity` is not yet a
separate operation.
* \[x] Host/device upload, download, and device-to-device copy where applicable.
* \[x] `reshape` and `flatten` — available through contiguous `view`.
* \[x] `transpose` / `permute` — views for any axis order (`Tensor::permute`); `contiguous()` packs them.
* \[x] `contiguous` — copy a strided view into a packed row-major buffer.
* \[x] `argmax(x, axis)` — last-axis integer predictions for classification; ties select the first
index and the first NaN selects its index (CPU, float32 input, int64 output).

**Acceptance demo:** run `XW + b`, then sigmoid for binary classification or
softmax for multiclass classification. Run a two-layer ReLU network and compare
with a reference. This supports inference, not training by itself.

**Current project status:** the CPU float32 path now includes reverse-mode
autograd for the implemented elementwise, reduction, bias, and matrix multiply
operations, and a runnable MLP example (`examples/mlp_xor.cpp`) that writes its
loss and update step from those operations. All five additional activations below (`gelu`,
`silu`, `leaky_relu`, `elu`, `softplus`) record autograd through their backward kernels. Backward runs
in topological order, so tensors used by several ops get all their gradients (see
[Autograd graph execution](#autograd-graph-execution)). Softmax, log-softmax and the losses (cross-entropy, MSE, binary
cross-entropy with logits) are back, with backward and autograd; SGD (with momentum and weight
decay), Adam and AdamW are back as fused in-place updates, and layer, RMS and batch normalization
have forward, backward and autograd. GPU backends,
backend-independent correctness infrastructure, and the broader vendor-kernel
coverage table remain separate work.

## P1 — Broader numerical and classical ML support

Implement these after P0 works end to end.

### Elementwise math and comparisons

* \[x] `abs` and `square` — absolute value and squaring (CPU, float32).
* \[x] `exp` and `sqrt` — exponential and square root (CPU, float32).
* \[x] `log` and `rsqrt`.
* \[x] `minimum`, `maximum`, and `clamp`.
* \[x] `eq`, `ne`, `lt`, `le`, `gt`, `ge` — CPU F32 comparisons producing Bool masks, with broadcasting.
* \[x] `where(mask, a, b)` — CPU Bool/F32 conditional element selection, with broadcasting; forward only.
* \[x] `tanh` — activation used by older networks and recurrent models.
* \[x] `pow` and `reciprocal`.
* \[x] `sin` and `cos` — rotary and sinusoidal position encodings.
* \[x] `erf` — exact GELU.
* \[x] `floor`, `ceil`, `round`, `trunc`, and `sign`.
* \[x] `log1p` and `expm1` — accurate near zero.
* \[x] `log2` and `log10`.
* \[x] `remainder`, `fmod`, and `floor\_div` — document the sign convention for
negative inputs.
* \[x] `tan`, `sinh`, `cosh`, and inverse trig (`asin`, `acos`, `atan`, `atan2`,
`asinh`, `acosh`, `atanh`) — rare in models, but in PyTorch's core set.
* \[x] `isnan` and `isinf`.
* \[x] `logical\_and`, `logical\_or`, `logical\_xor`, and `logical\_not` on boolean
masks.
* \[x] `bitwise\_and`, `bitwise\_or`, `bitwise\_xor`, `bitwise\_not`, and shifts —
integer masks and unpacking int4 weights.
* \[x] `cast` — CPU dtype conversion among F32, I32, F16 and BF16; see [CPU elementwise behavior](#cpu-elementwise-behavior).
* \[x] `bitcast` — reinterpret bits without converting values — between same-size dtypes, a new
tensor (CPU, parallel byte copy).
* \[x] `add\_n` — sum of many same-shaped tensors in one pass.
* \[x] `bucketize` / `searchsorted` — map values to bins given sorted boundaries.
* \[x] General broadcasting for elementwise operations — NumPy rules for binary arithmetic,
`pow`, `minimum`, `maximum`, comparisons and `where`.

### Additional reductions and linear algebra

* \[x] `min` and `prod`.
* \[x] `sum\_of\_squares`, `any`, and `all` — whole tensor or one axis with `keepdim`; `any` and
`all` take F32 or Bool and give Bool; see
[CPU reductions, scans, norms and sorting](#cpu-reductions-scans-norms-and-sorting).
* \[x] `argmin(x, axis)` — last axis only, like `argmax`; ties select the first index and the
first NaN of a row is selected (CPU, float32 input, int64 output, sequential and parallel kernels).
* \[x] `cumsum` along an axis — top-p sampling and state-space models — inclusive, in double,
`reverse` for suffix sums; autograd.
* \[x] `logsumexp` as a standalone reduction — any axis, one pass with an online maximum; autograd.
* \[x] `sort` and `argsort`, with defined tie and stability rules — stable in both directions,
NaN last ascending and first descending, -0 equal to +0; LSD radix sort.
* \[x] L1/L2 norms, with explicit axes — `norm(x, p, axis)` for any p > 0 and p = inf, or the
whole tensor; autograd.
* \[x] Lp normalization, e.g. L2 `x / ||x||` — embedding and retrieval models —
`normalize(x, p, axis, eps)`, as PyTorch's `F.normalize`; autograd.
* \[x] Variance and standard deviation; specify population/sample convention and
use a numerically stable algorithm where practical — `var` and `std`, Welford, `correction`
default 1; see [CPU variance and standard deviation](#cpu-variance-and-standard-deviation).
* \[x] Batched `matmul` (`gemm_strided_batched`), with NumPy-style batch broadcasting.
* \[x] `outer(x, y)` — outer product, as `ger(1, x, y)`; also appears in gradient formulas.
* \[x] `einsum` — lowered to permute, reshape, and batched GEMM — any number of operands (pairwise,
left to right), implicit output; no ellipsis and no repeated letter within a term; autograd.
* \[x] Pairwise squared Euclidean distances, initially composed from reductions
and GEMM; clamp small negative roundoff artifacts to zero — `pairwise_squared_distances(x, y)`,
2-D or batched, one GEMM and one pass for the norms and the clamp; autograd.

### Indexing and shape operations

* \[x] `slice` — `Tensor::slice(dim, start, end, step)`, a view; Python-style clamping, step ≥ 1.
* \[x] `select` and `diagonal` — single-index and diagonal views. Also building a
diagonal matrix from a vector and overwriting a diagonal.
* \[x] `as\_strided` — general strided view, once views are supported — `Tensor::as_strided`,
bounds-checked, overlapping views allowed, autograd through a deterministic strided scatter-add.
* \[x] `concat` and `split` along a selected axis (`split` returns views).
* \[x] `stack` / `unstack` — join along, or split into, a new axis.
* \[x] `gather` / row selection with integer indices and bounds validation (CPU).
* \[x] `gather\_nd` / `scatter\_nd` — multi-dimensional index tuples — ONNX / TensorFlow semantics
(`batch_dims` for `gather_nd`; `scatter_nd` set or add, and into zeros); autograd.
* \[x] Boolean-mask selection (`masked\_select`, ONNX `Compress`).
* \[x] `one\_hot` — I64 indices/output, explicit positive class count, CPU.
* \[x] `hardmax` (one-hot of the argmax).
* \[x] `unique` — output shape depends on data, like `nonzero` — sorted values, inverse indices and
counts (torch's rules), from `sort` and the two-pass dynamic-size rule.
* \[x] `broadcast\_to` / `expand` — `Tensor::expand`, a zero-stride view.
* \[x] `unsqueeze` — metadata-only (`Tensor::unsqueeze`).
* \[x] `squeeze` — metadata-only.
* \[x] `repeat` / tile.
* \[x] `pad` — constant, reflection and replication modes.
* \[x] `flip` and `roll`.
* \[x] `reverse\_sequence` for variable-length sequences — any sequence and batch axes; autograd.
* \[x] `depth\_to\_space` / `space\_to\_depth` (pixel shuffle) — super-resolution.
`batch\_to\_space` / `space\_to\_batch` are the batch-axis equivalents — DCR and CRD orders;
TensorFlow's N-d `space_to_batch_nd` / `batch_to_space_nd` with padding and crops; autograd.
* \[x] `tril` / `triu` — build causal masks.
* \[x] `arange` — index and position tensors.
* \[x] `index\_select` (CPU).
* \[x] `scatter` and `scatter\_reduce` beyond scatter-add.
* \[x] `slice\_scatter`, `select\_scatter`, and `index\_put` — write values into part
of a tensor, e.g. KV-cache updates (also `diagonal\_scatter`).
* \[x] `masked\_scatter` — fill masked positions from a source tensor.
* \[x] `nonzero` — output shape depends on data; the dynamic-shape rule is in
[CPU shape, indexing and scatter ops](#cpu-shape-indexing-and-scatter-ops).

### Losses and evaluation

* \[x] Mean squared error (MSE) as an op: `mse_loss` (CPU, float32, forward and backward).
* \[x] Binary cross-entropy **with logits**, using a stable formula:
`binary_cross_entropy_with_logits` = max(x, 0) - x t + log1p(exp(-|x|)).
* \[x] `log\_softmax`, using stable log-sum-exp: computed as (x - max) - log(sum exp(x - max)).
* \[x] Multiclass cross-entropy **with logits**, with integer class labels: `cross_entropy`, fused
log-softmax and NLL per row.
* \[x] Negative log-likelihood loss on log-probabilities.
* \[x] Huber / smooth-L1 loss and KL divergence.
* \[x] Label smoothing for cross-entropy.
* \[x] Accuracy, composed from `argmax`, comparisons, and reductions.

Loss APIs should expose `none`, `sum`, and `mean` reduction modes. The initial
version can choose one mode if it is explicit and tested. Done: every loss takes
`Reduction::None`, `Sum` or `Mean` (the default); reduced losses add fixed chunks in order, so they
give the same bits at every thread count.

## P2 — Training small dense models

Training needs more than forward kernels: gradients, parameter state, graph
execution rules, and an update loop. Start with manually constructed backward
graphs if a full automatic differentiation system would exceed scope.

### Backward operations

* \[x] Elementwise gradients for arithmetic, ReLU, sigmoid, and tanh.
* \[x] GEMM gradients using transposed GEMMs.
* \[x] Bias gradients and reduction gradients using sum/broadcast.
* \[x] MSE and cross-entropy-with-logits gradients (`mse_loss_backward`, `cross_entropy_backward`,
`binary_cross_entropy_with_logits_backward`), also recorded by autograd.
* \[x] Softmax/log-softmax backward when required independently of fused losses
(`softmax_backward`, `log_softmax_backward`).
* \[x] `sum\_to\_shape` — reduce broadcasted gradients back to an input's shape (public op, CPU
parallel kernel; autograd's `reduce_gradient` calls it).
* \[x] Gradient accumulation for parameters used by multiple graph branches. Leaf tensors
accumulated before; an intermediate tensor used twice passed only its first gradient upstream,
because backward did not run in topological order (`tests/core/autograd_test.cpp` showed it:
`sum(exp(x) * exp(x))` got half its gradient). Backward now runs in topological order.
* \[x] Embedding indexing gradients use deterministic scatter-add; repeated indices accumulate.
* \[x] Backward for general `gather` / `index_select` (`gather_backward`, `index_select_backward`,
also recorded by autograd).

A mathematical backward formula may use existing primitives rather than a new
kernel. For example, GEMM backward can dispatch two existing GEMM operations.

### Parameter initialization and optimizer operations

* \[x] Seeded `uniform` and `normal` random initialization, Philox4x32-10, CPU F32.
* \[x] `bernoulli` sampling — CPU F32 zeros/ones with explicit probability.
* \[x] `randperm` — data shuffling.
* \[x] Xavier/He initialization built from random generation and scaling (`xavier_uniform`,
`xavier_normal`, `kaiming_uniform`, `kaiming_normal`).
* \[x] `sgd` parameter update, in place, with optional momentum and weight decay (CPU, F32).
* \[x] `adam` with optimizer state and bias correction (CPU, F32, fused single pass).
* \[x] `adamw` — Adam with decoupled weight decay; the usual optimizer for
transformer training (CPU, F32, fused single pass).
* \[x] Gradient zeroing and optional global-norm clipping: `Tensor::zero_grad()` and
`clip_grad_norm` (torch's `clip_grad_norm_`, any p-norm or infinity).
* \[x] Optional dropout forward/backward with saved masks and explicit train/eval
behavior.

### Useful accumulation primitives

* \[x] Grouped sums/counts or scatter-add for centroid updates and embeddings.
Segment reductions (`segment\_sum`, unsorted segment sum/max/min/prod) are the
same operation keyed by a segment id — `segment_sum`, `unsorted_segment_sum`, `_max`, `_min`,
`_prod` (CPU, deterministic: rows grouped by segment and added in row order; forward and backward).
* \[ ] Define determinism guarantees when GPU atomic accumulation is used.

**Runtime requirements:** save or recompute values needed by backward; distinguish
parameters from ordinary inputs; manage gradient lifetimes; sequence stateful
updates after gradient computation. Random state and parameter updates must not be
removed or reordered as if they were pure arithmetic.

**Acceptance demo:** train a small linear/logistic regression model, then an MLP.
Check gradients against finite differences on small inputs and verify decreasing
loss on a controlled dataset.

## P3 — Convolutional networks and normalization

### Convolution and pooling

* \[x] `conv2d` forward, with one documented layout, e.g. NCHW — CPU float32, NCHW; see
[CPU convolution and pooling](#cpu-convolution-and-pooling).
* \[x] Stride and padding, then dilation and groups if needed — stride and zero padding per
dimension; dilation and groups (since 2026-11-25) through `conv2d_grouped` kernels.
* \[x] Simple direct convolution reference implementation — the double-precision test reference
in `tests/reference/conv.hpp`.
* \[x] Optional im2col + GEMM implementation; account for temporary memory costs — the column
matrix is `C_in * kH * kW` by `H_out * W_out` floats, one image at a time.
`col2im` is its inverse, used by transposed convolution and backward.
* \[x] Max pooling (returning indices, for backward and `max\_unpool`) and average
pooling — `max_pool2d` and `avg_pool2d`, CPU float32, forward and backward.
* \[x] Adaptive / global average pooling — classifier heads, e.g. ResNet. Also
global max pooling — `adaptive_avg_pool2d`, `global_avg_pool2d`, `global_max_pool2d` (CPU,
forward and backward); see [CPU convolution and pooling](#cpu-convolution-and-pooling).
* \[ ] Lp pooling (backlog).
* \[x] `conv1d` — audio and sequence models, e.g. Whisper's front end and Mamba's
short causal convolution — lowered to `conv2d` on `[N, C, 1, L]`, with stride, padding,
dilation and groups.
* \[x] Depthwise convolution kernel (`groups == channels`) — mobile CNNs; the
general grouped-convolution path is slow for this case — a direct per-plane kernel (no im2col),
taken whenever `groups == C_in` (channel multiplier any).
* \[x] Transposed convolution (`conv\_transpose2d`) — decoders and U-Net
upsampling — the data gradient of the matching `conv2d`, with stride, padding, output padding,
dilation and groups.
* \[x] `conv\_transpose1d` — lowered to transposed 2D convolution with height 1;
stride, padding, output padding (below stride), dilation, groups and autograd.
* \[ ] 3D convolution, 3D transposed convolution, and 3D pooling — video and
medical imaging.
* \[ ] Deformable convolution — learned sampling offsets; detection models.
* \[x] Upsampling: nearest and bilinear interpolation — `upsample_nearest2d`,
`upsample_bilinear2d` (`align_corners` either way), PyTorch's index rules, forward and backward.
* \[ ] Bicubic upsampling (backlog).
* \[ ] `grid\_sample` — bilinear sampling at given coordinates; spatial
transformers and optical flow. `affine\_grid` builds the coordinates.
* \[ ] Non-maximum suppression, ROI Align, and ROI pooling — object detection.
* \[x] Convolution and pooling backward if training is in scope — `conv2d` (data, weight, bias),
`max_pool2d` and `avg_pool2d`, with CPU autograd.

### Normalization

* \[x] `layer_norm` forward, including epsilon and learned scale/bias, over any number of trailing
dimensions (CPU, F32); `rms_norm` likewise, without centering or bias.
* \[x] `batch_norm` inference using stored running statistics (`[N, C, ...]`, CPU, F32).
* \[x] `batch_norm` training and running-statistic updates (batch statistics; running variance gets
the unbiased estimate, as in PyTorch).
* \[x] Group normalization — diffusion U-Nets and small-batch training. Instance
normalization is the case of one group per channel (`group_norm`, `instance_norm`, forward,
backward and CPU autograd).
* \[ ] Local response normalization — older CNNs such as AlexNet.
* \[x] Normalization backward for `layer_norm`, `rms_norm` and `batch_norm` (training and
evaluation), with CPU autograd.

### Additional activations

* \[x] `silu` (swish), `x \* sigmoid(x)` — CPU F32 forward.
* \[x] `gelu` — Gaussian CDF and tanh approximation, CPU F32 forward.
* \[x] `leaky\_relu`, `elu`, and `softplus` — CPU F32 forward, backward and autograd; see
  [CPU elementwise behavior](#cpu-elementwise-behavior) for parameters and numeric conventions.

* \[x] `hardswish`, `hardsigmoid`, and `relu6` / `hardtanh` — mobile CNNs.
* \[x] `prelu` — leaky ReLU with a learned slope.
* \[x] Squared ReLU, `relu(x)^2` — used in some recent LLMs.
* \[x] `selu`, `celu`, `mish`, `softsign`, `hardshrink`, `softshrink`, and `thresholded\_relu` (CPU F32 forward).

`gelu`, `silu`, `leaky_relu`, `elu` and `softplus` record autograd through `gelu_backward`, `silu_backward`, `leaky_relu_backward`, `elu_backward` and `softplus_backward`.

### Recurrent networks

* \[x] Vanilla RNN, LSTM, and GRU cells — `rnn_cell`, `lstm_cell`, `gru_cell`,
composed from GEMM, sigmoid, and tanh, with autograd. Inputs `[N,I]`, states `[N,H]`,
weights `[G*H,I]` and `[G*H,H]`, optional independent biases `[G*H]`; gate order
matches PyTorch (LSTM i/f/g/o, GRU r/z/n). GRU applies reset after the recurrent
candidate affine, including its bias. LSTM returns both hidden and cell states.
A fused cell kernel is optional. See the [December 13 results](benchmarks/asja-ryzen9-5900x-2026-12-13.md).

**Acceptance demo:** a small CNN inference graph. Training it requires the matching
backward operations; forward-only support is not sufficient.

## P4 — Transformer inference and advanced extensions

This is a stretch tier. Reuse earlier primitives before writing specialized fused
kernels.

* \[x] Embedding row lookup and backward; CPU F32 with I64 indices and repeated-index accumulation.
* \[x] Batched GEMM with transpose support for attention scores and weighted sums
(`gemm_strided_batched`).
* \[x] Scaled dot-product attention: `softmax(QK^T / sqrt(d) + mask) V` — `attention`, the naive
algorithm from existing ops, forward only.
* \[x] Causal, padding, and sliding-window masks, with defined all-masked-row
behavior: a `causal` flag and any Bool mask (padding and sliding windows are masks); a query whose
keys are all masked gets zeros.
* \[ ] Relative position bias and ALiBi — biases added to attention scores
(T5, SAM, BLOOM).
* \[ ] Window partition / unpartition for windowed attention (Swin, SAM).
* \[x] GELU activation — exact and tanh approximation, CPU F32 forward only.
* \[x] LayerNorm and RMSNorm (`layer_norm`, `rms_norm`, forward and backward). Not done: Gemma's
`(1 + w)` scale and gated RMSNorm.
* \[ ] Positional encodings or rotary positional embeddings, model-dependent.
* \[ ] Gated MLP activations: SwiGLU and GeGLU, `act(xW) \* (xV)` — standard in
LLaMA-family models.
* \[ ] Grouped-query and multi-query attention — several query heads share one
K/V head, shrinking the KV cache.
* \[ ] Multi-head latent attention (DeepSeek) — K/V compressed into a low-rank
latent vector to shrink the KV cache further.
* \[ ] Optional KV cache for incremental decoding, with explicit state/lifetimes.
* \[ ] Paged KV cache — fixed-size blocks plus a block table, as in vLLM's
PagedAttention; needs a row-scatter write kernel.
* \[ ] Optional top-k selection for prediction or sampling.
* \[ ] Sampling: temperature, top-p (sort + cumsum), and multinomial draw.
* \[ ] Logit processing before sampling: repetition / presence penalties and
logit soft-capping (`cap \* tanh(x / cap)`).

Advanced performance work, only after a correct baseline:

* Register tiling, vectorized loads, and double-buffered tiles for the 16×16 GEMM.
* Subgroup-reduction GEMV and cooperative-matrix (tensor core) GEMM on Vulkan, as
in the group's NT-2026 paper; neither is in the repository yet (the Vulkan `gemv` reduces in
shared memory).
* Fused attention to reduce intermediate memory traffic: FlashAttention-style
tiling with an online softmax, so the full score matrix is never stored.
* Float16/BFloat16 storage and mixed-precision accumulation on supported hardware.
* Quantized matrix multiplication with documented scale/zero-point semantics.
* Weight-only int4/int8 GEMM with per-group scales (AWQ, GPTQ, llama.cpp block
formats), plus matching quantize/dequantize kernels; FP8 where hardware has it.
* Integer convolution and dynamic (runtime-computed scale) quantization, as in
ONNX `ConvInteger` and `DynamicQuantizeLinear`.
* Fake quantization — simulated rounding for quantization-aware training.
* Fused LLM blocks: residual add + RMSNorm, and SiLU-and-multiply for SwiGLU.
* Sparse operations, only if a target workload actually needs them, e.g.
sparse–dense matmul (SpMM) for graph neural networks, and sparse↔dense
conversion.

**Acceptance demo:** a small transformer block with fixed weights and reference
outputs. A full language-model serving system is outside the initial scope.

## P5 — Newer model families (research stretch)

Operations behind architectures common in current models but outside a classic
transformer. Each is a substantial project; pick at most one.

### Mixture of experts

* \[ ] Router — softmax or sigmoid scores, then top-k experts per token. Grouped
top-k (DeepSeek-V2/V3) first picks a few groups of experts — in DeepSeek-V2,
the experts on each device — then the top experts within those groups.
* \[ ] Token dispatch and combine — gather tokens per expert, then weighted
scatter-add back.
* \[ ] Grouped / indexed GEMM — one call over many small expert matrices with
different token counts.

### State-space and linear-attention models

* \[ ] Selective scan — Mamba's input-dependent recurrence, computed as a parallel
scan.
* \[ ] Short causal `conv1d` with carried state for incremental decoding.
* \[ ] Linear-attention recurrences: RWKV, gated linear attention, gated delta net.

### Diffusion models

* \[ ] Sinusoidal timestep embedding.
* \[ ] Cross-attention — scaled dot-product attention with K/V from a second input.
* \[ ] U-Net blocks: GroupNorm + SiLU + conv, upsampling, skip-connection concat.

### Signal processing and recommendation

* \[ ] Real FFT (1D and 2D), inverse FFT, and STFT — audio front ends. Needs a
complex dtype with `real`, `imag`, and magnitude.
* \[ ] Hann, Hamming, and Blackman windows, and a mel filterbank matrix — log-mel
spectrograms, e.g. Whisper's input.
* \[ ] `embedding\_bag` — summed or averaged lookups for recommendation models.

**Acceptance demo:** one MoE layer or one Mamba block, checked against a reference
implementation.

## Which kernels unlock which algorithms?

|Workload|Required operations|
|-|-|
|Linear regression inference|GEMM/matvec, bias addition|
|Logistic regression inference|GEMM/matvec, bias addition, sigmoid|
|Multiclass linear classifier|GEMM, bias addition, softmax, argmax|
|Dense neural network inference|GEMM, bias addition, ReLU/sigmoid/tanh|
|Regression/classification training|Forward operations, losses, gradients, SGD|
|K-means|Distances, argmin, grouped sums/counts, division|
|CNN inference|Convolution, activation, pooling, dense layers|
|Transformer block inference|Embeddings, batched GEMM, masking, softmax, normalization, activation|
|LLaMA-style decoder|RMSNorm, RoPE, grouped-query attention, SwiGLU, KV cache, sampling|
|Mixture-of-experts LLM|Router top-k, token dispatch/combine, grouped GEMM|
|Mamba / state-space model|Selective scan, causal conv1d, SiLU, softplus|
|Diffusion U-Net|Convolution, GroupNorm, SiLU, upsampling, timestep embedding, attention|
|Speech, Whisper-style|STFT, conv1d, GELU, transformer encoder–decoder|
|Mobile CNN|Depthwise convolution, hardswish, global average pooling|
|Object detection|Convolution, upsampling, non-maximum suppression, ROI Align|
|RNN / LSTM|GEMM, sigmoid, tanh, elementwise arithmetic|

Other ML algorithms can require additional numerical methods. For example, robust
least-squares solvers may need QR/SVD, PCA needs eigendecomposition or SVD, and
Gaussian processes need Cholesky factorization, triangular solves, and
determinants. Those are substantial extensions, not implied by basic BLAS support.
ONNX's string, sequence, optional, and image-decoding operators and LiteRT's
hash tables are preprocessing rather than numerical kernels and are out of scope.
So are multi-GPU collectives (all-reduce, all-gather) and tensor-parallel layers,
since distributed execution is not a goal.

## Implementation strategy for every operation

1. Specify input/output shapes, dtype, broadcasting, and error cases.
2. Implement a simple CPU reference and small hand-checkable tests.
3. Register shape inference and execution in the graph runtime.
4. Add an optimized CPU implementation where measurements justify it.
5. Add the selected GPU backend implementation for important workloads.
6. Test CPU/GPU agreement using operation-appropriate tolerances.
7. Benchmark a shape sweep, including small inputs and awkward dimensions.
8. Add tuning candidates only when multiple correct configurations exist.

Maintain a support table per operation: CPU reference, optimized CPU, GPU backend,
backward support, and tests. Report missing implementations explicitly. Forced
GPU execution should fail for unsupported operations; automatic placement may
choose CPU and insert the required transfers.

## Optimization order

Optimize the dominant costs rather than every operation equally:

1. Persistent GPU buffers and elimination of unnecessary transfers.
2. GEMM, followed by reductions and softmax.
3. Buffer reuse and avoidance of needless tensor copies.
4. Fused elementwise chains and GEMM + bias + activation.
5. Convolution or attention, only when included in the target workload.

Fusion is an execution optimization, not a requirement for separate public APIs.
For example, `matmul → bias\_add → relu` can remain three graph nodes while an
optimized plan dispatches one supported fused implementation.

**Recommended course-project target:** P0, the P1 operations needed for losses and
benchmarks, and a well-tested CPU/GPU execution path with autotuning. Add P2 only
if training is an agreed goal; P3, P4, and P5 are optional expansions.
