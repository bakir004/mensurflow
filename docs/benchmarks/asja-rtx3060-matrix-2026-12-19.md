# Asja matrix-family handoff

Implemented F32 forward `matmul`, `gemm` and `gemm_strided_batched` on CUDA and
Vulkan. Base is `9aa2e73` plus the local matrix changes. The existing contiguous
Vulkan matmul and CUDA dot remain in place. No CPU matmul blocking or threading
defaults changed.

## Implementation

- CUDA matrix code lives separately in `src/backends/cuda/matrix.cpp`. Ordinary
  and transposed matrices go directly to cuBLAS SGEMM. Regular flattened batches
  use SGEMM strided-batched; irregular broadcast patterns use per-matrix calls.
  Other matrix strides pack with device-to-device transfers. Completion events
  retain inputs, outputs and temporary packs until work finishes.
- Vulkan adds a tiled strided GEMM shader, with alpha/beta and an optional C
  epilogue. Broadcast strides need no materialization. Batched GEMM records one
  dispatch per matrix; the existing stream owns bindings until completion.
- The public GPU GEMM routes through the matrix family, avoiding dependencies on
  missing Vulkan elementwise/scaling kernels. Empty-K products stay on device.
  The shared batch iterator selects views without copying data through the host.
- CPU GEMM now scales C with differentiable multiplication instead of flattening
  it into `scal`. This fixes noncontiguous C and missing gradients for C. GPU
  autograd remains unsupported by the existing CPU-only engine.

## Verification

Windows, Ryzen 9 5900X, RTX 3060 12 GB, driver 617.42, MSVC 1951 Release,
CUDA Toolkit 13.4.92, Vulkan SDK 1.4.363.1. Both GPU backends and tracing enabled.

- Complete regression suite: **59/59 passed**, 108.26 seconds.
- Final `gpu_matrix_test --require-gpus --require-validation`: CPU, CUDA and
  Vulkan scalar-reference checks pass. Synchronization validation and shader
  access analysis enabled; **zero validation errors**, also with forced staging.
- Covers rectangular tile tails, deep K, all transpose flags, sliced matrices,
  nonzero offsets, strided C, multi-axis batch broadcasting, shared B, vector
  bias, empty batches/K, and beta-zero C containing NaNs. CPU GEMM gradients are
  checked for all transpose combinations.
- A twelve-operation chain releases intermediates before readback. Trace checks
  find no host transfers or Vulkan waits between its operations.
- Disabling validation makes the strict validation control fail as expected.
  `spirv-val --target-env vulkan1.2` accepts the new shader.
- Existing batched-GEMM tests now exercise explicit GPU execution where
  implemented, instead of assuming every GPU lacks the kernel.
- Dashboard runner checks all three operations on both GPUs at sizes 64 and 256
  against CPU results: all twelve comparisons pass. Vulkan GPU timestamp spans
  are reported; CUDA currently has no GPU timestamp metric in this tool.

## Measurements

Inputs are resident before timing. Public API latency includes output allocation,
dispatch and synchronized one-element readback, but excludes output destruction.
These are **wall times**, not GPU-only kernel durations. Validation is disabled.
Three warm-ups and nine timed samples per round, three rounds. Table entries are
the median of the three round medians; each CPU entry uses its best measured cap
among 1, 12 and 24. Raw samples retain minima, maxima and all thread counts.

| Operation / shape | CPU ms (cap) | CUDA/cuBLAS ms | Vulkan ms |
|---|---:|---:|---:|
| matmul, 1024 cubed | 1.9093 (24) | 0.6327 | 1.0717 |
| GEMM, 1024 cubed, alpha=.75, beta=-.5 | 3.4386 (24) | 0.6945 | 1.0969 |
| batched GEMM, batch 1, 1024 cubed | 2.4270 (12) | 0.6805 | 1.0365 |
| batched GEMM, batch 16, M/N/K=65/67/17 | 0.0482 (12) | 0.0625 | 0.3198 |

Vulkan is about 1.69x slower than the cuBLAS-backed API on the square matmul.
The small-batch result exposes dispatch/host overhead: Vulkan's per-matrix path
is about 5.12x slower than CUDA and 6.63x slower than the best measured CPU cap.
Do not interpret this as a finished performance optimization. CPU batch-1 GEMM
at cap 24 had an outlying round median of 11.1101 ms (other rounds 2.3133 and
2.5501 ms); the raw data is retained and the table selects cap 12 across rounds.

The separate dashboard runs use its own input/alpha/beta settings. At size 256,
Vulkan GPU timestamp medians are 0.046240 ms for matmul, 0.051296 ms for GEMM and
1.055616 ms for batch-16 GEMM. Do not compare those directly to the API table's
different shapes and timing boundaries.

## Reproduce and remaining work

Exact build/test commands and hardware metadata are in
[metadata.json](raw/asja-matrix-2026-12-19/metadata.json). Set `VK_LAYER_PATH` to
the SDK's Bin directory, make CUDA runtime DLLs available on PATH, and enable
`MENSURFLOW_VULKAN_VALIDATION=1` plus
`VK_KHRONOS_VALIDATION_SYNCVAL_SHADER_ACCESSES_HEURISTIC=true` for strict checks.
Use `MENSURFLOW_VULKAN_STAGING=1` for the staging repeat. Disable validation for
benchmarks.

- Independent AMD verification remains Vedad's handoff; these new paths have
  only been measured and validated on NVIDIA locally.
- PyTorch is 2.15.0+cpu (MKL 2026.2), so there is no matched PyTorch CUDA result.
  The CUDA measurements use the actual cuBLAS-backed library path.
- No `.env` database configuration exists in this checkout. Results are saved
  in repository artifacts; shared database upload remains pending.
- Vulkan batches still dispatch per matrix. A Z-grid batched shader and cheaper
  device packing for broadcast-heavy CUDA views are follow-up performance work.
  No multi-stream scheduler or online-tuner rewrite is included.

[Full benchmark samples](raw/asja-matrix-2026-12-19/matrix-benchmark.csv),
[suite output](raw/asja-matrix-2026-12-19/tests-final.log),
[strict validation](raw/asja-matrix-2026-12-19/matrix-contract-final.log),
[forced staging](raw/asja-matrix-2026-12-19/matrix-contract-staging.log).
