# Kernel coverage

Every forward op of the library, on each backend, and how it runs there. Backward ops and autograd are left out
(they come later, see [`FINAL_PLAN.md`](FINAL_PLAN.md)). The speed of every op against PyTorch is in
[`OPS_BENCHMARKS.md`](OPS_BENCHMARKS.md).

## Against the old library

The old library (`7f8f676`) had the same forward ops, but outside BLAS only the CPU ran them (CUDA had its own
elementwise and reduction kernels too). Every one of them now runs on all four backends:

| | Old library | Now |
|---|---|---|
| Forward op functions | 203 | 221: every old one, under the same name except `binary_cross_entropy_with_logits` (now `bce_with_logits`) and `fans` (internal to the initializers now), plus `max_pool2d_with_indices`, `cumprod`, the `*_device` helpers and the views that were `Tensor` methods (`reshape`, `view`, `permute`, `slice`, ...) |
| On the CPU | all | all |
| On Metal | BLAS level 3 (own GEMM) and `dot` | all |
| On Vulkan | BLAS levels 1–3 | all |
| On CUDA | BLAS, elementwise, reductions | all |
| Backward ops | 44 | none yet (autograd comes later) |

Every GPU result is checked against the CPU by `tests/gpu_parity_test.cpp` (144 cases) and the per-group tests.
On CUDA the kernels are compiled from the same sources as on Metal and Vulkan, but have not yet run on an NVIDIA GPU.

## How each backend runs an op

An op runs in one of three ways:
- **a vendor library:** Accelerate or OpenBLAS on the CPU, MPS on Metal, cuBLAS on CUDA;
- **one of our kernels;**
- **composed:** the op is a few calls of other ops, each of which runs one of the above, so it runs wherever they do.

**The GPU kernels are written once.** Each one is a file in `src/backends/kernels/` that `prelude.h` turns into
GLSL for Vulkan (compiled by glslc at build time), MSL for Metal and CUDA C for CUDA (both compiled at run
time, by Metal and NVRTC). So Metal, Vulkan and CUDA run exactly the same kernel.

| GPU kernel | What it does | Ops that run on it |
|---|---|---|
| `map` | one output per element: every unary and binary op, broadcasting and strided inputs in place | the elementwise ops, `cast`, `copy`, `contiguous` and every movement copy |
| `where` | select by a mask | `where`, `tril`/`triu`, `dropout`, masks in `attention` |
| `generate` | values from the element index | `arange`, `full_like`, `uniform`, `normal`, `bernoulli` |
| `reduce` | tree reductions: a thread per output for short runs, a workgroup per output, or split over workgroups in 2 passes for long ones | `sum`, `mean`, `prod`, `max`, `min`, `sum_of_squares`, `sum_of_abs`, `any`, `all`, `argmax`, `argmin`, global pooling |
| `rows` | a workgroup per row: statistics folded in shared memory, then the row written, all in one kernel | `softmax`, `log_softmax` (with attention's causal mask applied inside), `layer_norm`, `rms_norm`, `group_norm`, `instance_norm`, `var` and `std` along the last axis |
| `conv` | direct convolution (a thread per output, for few taps per output: depthwise), or an implicit gemm (64-channel × 128-pixel tiles, the input under the taps loaded into shared memory, 4 × 8 outputs per thread); padding by bounds checks, no copy | `conv2d`, `conv1d`, `conv_transpose2d`, `conv_transpose1d` |
| `pool` | a thread per output over its window, padding by bounds checks; nearest and bilinear resampling from computed coordinates | `max_pool2d`, `max_pool2d_with_indices`, `avg_pool2d`, `adaptive_avg_pool2d` (equal cells), `upsample_nearest2d`, `upsample_bilinear2d` |
| `triangle` | the triangle test from each element's index | `tril`, `triu` (f32) |
| `scan` | prefix sums and products | `cumsum`, `cumprod` |
| `dot`, `gemv`, `ger` | BLAS levels 1 and 2 | `dot`, `gemv`, `matvec`, `ger` (Metal and Vulkan) |
| `gather` | reads at index tensors or computed offsets | `gather`, `index_select`, `embedding`, `gather_nd`, `reverse_sequence`, `masked_scatter`, `upsample_*` |
| `scatter` | writes at indices: assign, or atomically add, multiply, max or min | `scatter`, `scatter_reduce`, `index_put`, `one_hot`, `scatter_nd`, the unsorted segment ops |
| `offsets` | flat offsets from n-d indices | `index_put`, `gather_nd`, `scatter_nd` |
| `compact` | keeps the marked elements, in order (a scan of the mask, then a write) | `masked_select`, `nonzero`, `unique` |
| `sort` | bitonic sort along an axis, with indices: every pass on up to 2048 elements in shared memory, 32-bit work indices (Apple GPUs have no 64-bit integer units) | `sort`, `argsort`, `unique`, `randperm` of lines up to 2048 |
| `radix` | stable LSD radix sort of lines longer than that: 4-bit digits, per pass a count per tile, a `scan` of the counts and a move ordered by digit in shared memory; passes of digits every key shares are skipped | the same ops, longer lines |
| `attention` | fused attention on Apple GPUs' SIMD-group matrix units: the scores never stored, the softmax on the matrices' registers, causal tiles skipped | `attention` on Metal (no mask, head dims up to 64) |
| `search` | binary search | `searchsorted`, `bucketize`, `segment_sum`'s ranges |
| `segments` | a workgroup per contiguous range of rows | `segment_sum` |

**Vendor libraries:**
- **MPS (Metal):** `gemm` (and `matmul`) and `gemm_strided_batched`, through `MPSMatrixMultiplication`.
- **cuBLAS (CUDA):** `gemm`, `gemv`, `dot` (as a 1-row gemv, so the sum stays on the GPU) and
  `gemm_strided_batched` (`cublasSgemmStridedBatched`).
- **Vulkan has no vendor library:** its `gemm` is our shader `src/backends/vulkan/blas/gemm.comp`. It uses 64 × 64
  tiles with double buffering, vec4 loads and 8 × 4 micro-tiles, and takes the batch over the grid's z axis.
- **On the CPU:**
  - `gemm` goes to Accelerate (macOS) or OpenBLAS when the build finds one, else to our own tiled kernel.
  - Everything else is ours: OpenMP loops, with `#pragma omp simd` where `simd` is on. This includes `dot`,
    which beat Accelerate's single-threaded `sdot` by 2.7–15× from 1 M elements up.

## Every op

Legend:
- **Lib:** a vendor library.
- **K(x):** our kernel `x`.
- **C:** composed of other ops (named).
- **CPU:** every op has an OpenMP loop of its own (`src/backends/cpu/`) unless it's marked C. CPU ops take
  `threads` and `simd`.
- **GPU columns:** the same entry for Metal, Vulkan and CUDA unless the cell says otherwise. GPU kernels take
  `block` and `items`.

Every op that runs a kernel can be tuned per device with `--autotune`; a composed op passes its settings to the ops inside it.

### BLAS

| Op | CPU | Metal | Vulkan | CUDA |
|---|---|---|---|---|
| `gemm`, `matmul` | Lib (Accelerate/OpenBLAS), else own tiled kernel | Lib (MPS) | own shader (`gemm.comp`) | Lib (cuBLAS) |
| `gemm_strided_batched` | C: `gemm` per batch item | Lib (MPS, batched) | own shader, batch on z | Lib (`cublasSgemmStridedBatched`) |
| `dot` | own (OpenMP reduction) | K(dot) | K(dot) | Lib (`cublasSgemv`, 1 row) |
| `gemv`, `matvec` | C: `gemm` | K(gemv) | K(gemv) | Lib (`cublasSgemv`) |
| `ger` | C: `gemm` with k = 1 | K(ger) | K(ger) | K(ger) |
| `scal`, `asum`, `nrm2` | C: `mul`, `sum_of_abs`, `norm` | same | same | same |

### Elementwise

| Ops | CPU | GPU |
|---|---|---|
| Unary ops: `abs`, `neg`, `sign`, `square`, `sqrt`, `rsqrt`, `reciprocal`, `exp`, `expm1`, `log`, `log2`, `log10`, `log1p`, the 12 trigonometric and hyperbolic functions, `erf`, `ceil`, `floor`, `round`, `trunc`, `sigmoid`, `relu`, `relu6`, `leaky_relu`, `elu`, `selu`, `celu`, `gelu` (both forms), `silu`, `mish`, `softplus`, `softsign`, `hardsigmoid`, `hardswish`, `hardtanh`, `hardshrink`, `softshrink`, `thresholded_relu`, `squared_relu`, `clamp` | own, one table (`table.def`) | K(map), the same table |
| Binary ops: `add`, `sub`, `mul`, `div`, `pow`, `atan2`, `maximum`, `minimum`, `fmod`, `remainder`, `floor_div`, `axpy`, `bias_add`, `prelu`, the bitwise ops (`and`, `or`, `xor`, `not`) and shifts (i32, i64) | own | K(map) |
| `add_n` | C: `add` | C: `add` |
| The 6 comparisons and `isnan`, `isinf` (to bool), the 4 logical ops (bool) | own | K(map) |
| `where` | own | K(where) |
| `cast` (f32, i32, i64, bool), `copy` | own | K(map) |

### Reductions and scans

| Ops | CPU | GPU |
|---|---|---|
| `sum`, `mean`, `prod`, `max`, `min`, `sum_of_squares`, `sum_of_abs`, `any`, `all`, `argmax`, `argmin` | own (parallel over outputs, or over chunks of one long run) | K(reduce) |
| `var`, `std` | C: `mean`, `sub`, `sum_of_squares` | K(rows) over the last axis of a contiguous input, else C |
| `norm` (p = 1, 2, inf, other) | C: `sum_of_abs`, `sum_of_squares`, `max`, `sum` of a power | same |
| `logsumexp` | C: `max`, `sub`, `exp`, `sum`, `log` | same |
| `normalize` | C: `norm`, `div` | same |
| `sum_to_shape` | C: `sum`, `reshape` | same |
| `softmax`, `log_softmax` | C: `max`, `exp`, `sum`, `div` | K(rows) along the last axis of a contiguous input; other axes C |
| `cumsum`, `cumprod` | own | K(scan) |

### Normalization and losses

| Ops | CPU | GPU |
|---|---|---|
| `layer_norm`, `rms_norm`, `group_norm`, `instance_norm` | C: `mean`, `sub`, `square`, `rsqrt`, `mul`, `add` | K(rows), weight and bias applied in the same kernel |
| `batch_norm` | C: the same, over batch and space | same |
| `mse_loss`, `huber_loss`, `smooth_l1_loss`, `bce_with_logits`, `kl_div` | C: elementwise ops and one reduction | same |
| `cross_entropy`, `nll_loss` | C: `log_softmax`, `gather` of the labels, `mean` | same (K(rows) and K(gather) inside) |
| `accuracy` | C: `argmax`, `eq`, `mean` | same |

### Layers and linear algebra

| Ops | CPU | GPU |
|---|---|---|
| `conv2d`, `conv1d` (groups, stride, dilation, padding) | C: im2col copy, `gemm` per group (Accelerate/OpenBLAS) | K(conv): direct for up to 32 taps per output, else the implicit gemm |
| `conv_transpose2d`, `conv_transpose1d` | C: `conv2d` over the zero-inserted, padded input with the flipped weights | same, so K(conv) |
| `max_pool2d`, `avg_pool2d`, `adaptive_avg_pool2d` | C: `max` or `mean` over a strided window view (no copy) | K(pool); `adaptive_avg_pool2d` with unequal cells: C (`mean` per cell, `concat`) |
| `global_avg_pool2d`, `global_max_pool2d` | C: `mean` or `max` over H and W | K(reduce) |
| `max_pool2d_with_indices` | C: `max` and `argmax` over the window view, the window index mapped to the input's by integer ops | K(pool) |
| `upsample_nearest2d`, `upsample_bilinear2d` | C: `index_select` and elementwise ops | K(pool) |
| `attention` (mask, causal) | C: `gemm_strided_batched`, `softmax`, `gemm_strided_batched` | Metal (Apple7+, no mask, head dims up to 64): K(attention), one kernel; otherwise the same three, with the causal mask inside K(rows) |
| `lstm_cell`, `gru_cell`, `rnn_cell` | C: `gemm` and elementwise ops | same |
| `einsum` | C: `permute`, `reshape`, `gemm_strided_batched`, `sum`, `diagonal` | same |
| `pairwise_squared_distances` | C: `gemm`, `sum_of_squares`, `add` | same |

### Movement and views

| Ops | CPU | GPU |
|---|---|---|
| `reshape`, `view`, `permute`, `transpose`, `squeeze`, `unsqueeze`, `flatten`, `expand`, `broadcast_to`, `slice`, `select`, `diagonal`, `split`, `unstack`, `as_strided`, `bitcast` | views: no kernel, no copy | same |
| `contiguous`, `concat`, `stack`, `flip`, `roll`, `pad` (3 modes), `repeat`, `depth_to_space`, `space_to_depth`, `space_to_batch`, `batch_to_space` | C: views and strided copies (own copy loop) | K(map) copies of the same views |
| `tril`, `triu` | own | K(triangle) for f32; other dtypes C: `arange`, a comparison, `where` |
| `gather`, `index_select`, `reverse_sequence` | own | K(gather) |

### Indexing, sort and search

| Ops | CPU | GPU |
|---|---|---|
| `embedding`, `gather_nd` | own | K(gather) (`gather_nd`: K(offsets) first) |
| `scatter`, `scatter_reduce` (sum, prod, mean, amax, amin), `index_put` (and accumulate), `scatter_nd`, `one_hot` | own | K(scatter), atomics for the combining modes |
| `slice_scatter`, `select_scatter`, `diagonal_scatter` | C: a copy, then a write into its view | same |
| `masked_select`, `nonzero` | own | K(compact) |
| `masked_scatter` | own | C: `cumsum` of the mask for each element's source position, then K(gather) and `where` |
| `unique` (values, inverse, counts) | own | K(sort), then K(compact) and K(scatter) |
| `hardmax` | C: `argmax`, `eq` | same |
| `sort`, `argsort` | own | K(sort) |
| `searchsorted`, `bucketize` | own | K(search) |
| `segment_sum` (sorted ids) | own | K(search) for each segment's range, then K(segments) |
| `unsorted_segment_sum`, `_prod`, `_max`, `_min` | own | K(scatter) |
| `arange` | own | K(generate) |

### Random, optimizers and tensors

| Ops | CPU | GPU |
|---|---|---|
| `uniform`, `normal`, `bernoulli` | own | K(generate): the same counter-based hash of (seed, index) on every device, so a seed gives the same values everywhere |
| `dropout` | C: `bernoulli`, `where` | same |
| `randperm` | C: `argsort` of random keys | same |
| `xavier_*`, `kaiming_*` | C: `uniform` or `normal` | same |
| `sgd`, `adam`, `adamw` | C: elementwise ops | same |
| `clip_grad_norm` | C: `norm`, one read of the total, `scal` | same |
| `full_like`, `zeros_like`, `ones_like` | own | K(generate) |
| `to`, `copy_to_host`, `from_host` | the explicit moves | the backend's buffer copy |

## What is missing

- **Backward ops and autograd.** Deliberately out of scope for now.
- **f16, bf16 and u8.** The library has f32, i32, i64 and bool; GPU kernels for integers and bool exist where an
  op takes them (maps, reductions, indexing, sort).
- **CUDA is untested on hardware.** Every CUDA kernel passes a syntax check against a mock of the CUDA headers,
  but none has run on an NVIDIA GPU.
- **Composed ops cost extra passes over memory:** `logsumexp`, the losses, `batch_norm` and the optimizers are
  several kernels each, where a fused kernel would read the input once. [`OPS_BENCHMARKS.md`](OPS_BENCHMARKS.md)
  shows where that costs the most.
- **GPU kernels still behind PyTorch** (see the findings in [`OPS_BENCHMARKS.md`](OPS_BENCHMARKS.md)):
  - **attention on Vulkan and CUDA** writes the whole [L, S] score matrix (the fused kernel is Metal-only);
  - **sort** of lines up to 2048 is a bitonic network, and the radix sort takes 4-bit digits where PyTorch's
    take 8;
  - **dense convolution**, where PyTorch's MPS convolution has a better register blocking and Winograd for 3×3.
