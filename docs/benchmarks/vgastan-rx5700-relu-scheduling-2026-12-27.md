# CUDA `relu` and Vulkan scheduling on AMD: Vedad, RX 5700, 2026-12-27

Vedad's row of the [2026-12-26 plan](../weekly/2026-12-26-plan.md): CUDA F32 `relu`, a review of the
CUDA level-2 results, and native Vulkan scheduling measurements on the RX 5700.

- **CUDA `relu` is written but has not run on a GPU.** It compiles, links and passes every check that
  needs no NVIDIA GPU. The RTX 3060 run is one command (below).
- **CUDA level 2 has no failures.** All strict runs on the RTX 3060 passed. Two view cases were correct
  but very slow; a fix is written and, like `relu`, waits for the RTX 3060.
- **Independent Vulkan dispatches overlap on AMD.** Dependency levels cut GPU time by up to 7.3× and
  wall time by up to 2.9×. The RTX 3060 and M3 Pro runs showed no such overlap.

Machine: Ryzen 5 5500 (6 cores, 12 threads), Radeon RX 5700, driver 32.0.21043.19003, Windows 11,
MSVC 14.50 x64 Release, Vulkan SDK 1.4.363.1, tracing on. Revision `f564c12`; the `relu` parts also
have the uncommitted changes listed in the [worklog](../worklog/vedad-27-12-2026.md). Commands and
raw output: [`raw/vedad-rx5700-2026-12-27/`](raw/vedad-rx5700-2026-12-27/) (`metadata.json`).

## Required runs

| Family | Backend | Device | Revision | Status |
|---|---|---|---|---|
| Level 1, strict, normal and staging | Vulkan | RX 5700 | `f564c12` | pass, 0 validation errors |
| Level 2, strict, normal and staging | Vulkan | RX 5700 | `f564c12` | pass, 0 validation errors |
| Matrix, strict, normal and staging | Vulkan | RX 5700 | `f564c12`; staging on `f564c12` + relu | pass, 0 validation errors |
| Fork/join, serial and levels, normal and staging | Vulkan | RX 5700 | `f564c12` | pass, 0 validation errors |
| Full CTest, Vulkan + tracing | CPU, Vulkan | RX 5700 | `f564c12` + relu | 69/69, with the `elementwise_ops_test` fix below |
| Full CTest, CUDA build | CPU | no NVIDIA GPU | `f564c12` + relu | 65/65; the CUDA kernels were not run |
| Level 2, strict | CUDA | RTX 3060 (Asja) | `0b9e9e6` | pass |
| Levels 1 and 2, strict, with the new packing | CUDA | RTX 3060 | - | **pending** |
| `relu`, strict | CUDA | RTX 3060 | - | **pending** |

## CUDA `relu`

cuBLAS cannot express `relu`, so this is the backend's first kernel of its own. The source is embedded
in the library and compiled by NVRTC on the first call; the build still needs no nvcc.
[KERNELS.md](../KERNELS.md#gpu-elementwise-relu-on-cuda) has the design. Results must match the CPU
bit for bit, NaN payloads, `-0` and denormals included, and views are read in place on the GPU.

### What was checked without an NVIDIA GPU

| Check | Result |
|---|---|
| CMake finds CUDA 13.4.92; the whole backend compiles and links | yes; toolkit assembled from NVIDIA's pip wheels |
| `cuda_jit_test`: the real NVRTC compiles the embedded source for compute_75, 86 and 89 | pass |
| Generated code | `setp.lt.f32` + `selp.f32`, no denormal flushing |
| `ptxas` for the RTX 3060's sm_86 | assembles; no stack, no spills |
| `cuda_kernel_source_test`: the kernel source run on the CPU, thread by thread, over 24 views and indices beyond 2^32 | pass |
| Eleven deliberate kernel bugs | all caught (`cuda/kernel-mutations.log`) |
| `gpu_relu_test --require-cuda` here | fails with "no CUDA device", as it must |

**Not covered:** loading and launching through the driver, stream order, buffer lifetimes, residency
of `relu(matmul(a, b))`, and every CUDA timing. `gpu_relu_test --require-cuda` checks all of these except
the timing. For the chain it requires two CUDA kernels, 0 host copies and 0 host waits before the
result is read.

### RTX 3060 run

In a build with CUDA and tracing on:

```powershell
python benchmarks/run_gpu_weekly.py --out <dir> --phase relu
python benchmarks/run_gpu_weekly.py --out <dir> --phase tests
<build>/Release/gpu_level2_benchmark --rounds 10 > <dir>/level2-after.csv
```

The first runs the compile check, the strict `relu` test, the benchmarks and the dashboard check. The
second repeats the strict level-1, level-2 and matrix tests, because the shared CUDA code changed
(stream counters and view packing). The third measures the packing fix.

### CPU baseline

Wall time in ms: the median of ten round medians, at the fastest of 1, 6 and 12 threads. Every case is
checked bit for bit before timing.

| Case | Mensurflow | PyTorch |
|---|---:|---:|
| 4,096 | 0.0030 (1) | 0.0052 (1) |
| 1M | 0.049 (6) | 0.061 (6) |
| 16M | 6.54 (1) | 6.87 (12) |
| every 2nd of 8M | 3.68 (6) | 1.96 (12) |
| 4096² transposed | 19.6 (12) | 6.21 (6); 32.1 (1) with a row-major result |
| `relu(matmul)`, 1024² | 4.69 (12) | 4.85 (12) |

- 16M elements is limited by memory, so threads do not help.
- PyTorch returns a transposed result for a transposed input. Mensurflow always returns row-major, so
  the 32.1 ms figure is the matching one.
- Mensurflow is 1.9× slower on the stepped view: it packs the view first, then applies `relu`.

[Summary with spread](raw/vedad-rx5700-2026-12-27/relu/relu-cpu-summary.csv)

## CUDA level-2 review

There was nothing to fix for correctness: both strict RTX 3060 runs of `gpu_level2_test` passed on CUDA.
Asja's [ten-round summary](raw/asja-rtx3060-2026-12-27/level2-summary-10-rounds.csv) shows two slow
cases:

| Case (wall, ms) | CUDA | CUDA, contiguous | Vulkan, same view |
|---|---:|---:|---:|
| `gemv`, sliced 1024² | 10.13 | 0.058 | 0.131 |
| `ger`, transposed `a`, 4096² | 45.33 | 3.57 | 0.564 |

**Cause (from reading the code):** both go through `pack_block` in `cuda/pack.cpp`. It queued one
`cudaMemcpy2DAsync` of 4-byte pieces per row or column, so 1,024 and 4,096 copies.

**Fix, not yet run on a GPU:** `pack_block` now launches one strided copy kernel, `copy_strided`,
instead of the loop. `copy` of a view with three or more dimensions uses it too. The kernel passes the
same checks as `relu`; the speedup has not been measured. `gpu_level1_test` and `gpu_level2_test`
already cover these views on CUDA.

`pack_into` in `cuda/matrix.cpp` has the same per-row loop for `matmul` views that are strided in both
dimensions. It is unchanged, because Asja is working on that file's operation; `cuda::pack_matrix`
can replace it.

Contiguous `ger` at 4096² (3.57 ms, against 0.58 on Vulkan) is also slow. `scal` and `copy` are about as
slow at the same output size, which suggests the cost of allocating the output. Those runs used
`0b9e9e6`, before the CUDA memory pool in `3b172b2`, so measure again before changing anything.

## Vulkan scheduling on the RX 5700

`scheduling_benchmark`, validation off: three separate processes, each with 10 rounds of 30 iterations
per schedule, alternating. Times are medians over the three runs in µs; brackets give the range of the
three speedups. All outputs were bit-identical between schedules.

| Program | n | Wall, serial → levels | Speedup | GPU, serial → levels | Speedup | Overlap | Barriers |
|---|---:|---:|---:|---:|---:|---:|---:|
| chain | 64 | 266 → 269 | 0.99× [0.97–0.99] | 212 → 213 | 1.00× [1.00–1.00] | 0.99 | 8 → 8 |
| chain | 128 | 367 → 368 | 0.99× [0.98–1.00] | 315 → 314 | 1.00× [0.99–1.00] | 0.99 | 8 → 8 |
| chain | 256 | 597 → 604 | 0.99× [0.99–0.99] | 530 → 530 | 1.00× [1.00–1.00] | 1.00 | 8 → 8 |
| chain | 512 | 1217 → 1225 | 1.00× [0.99–1.00] | 1117 → 1116 | 1.00× [1.00–1.00] | 1.00 | 8 → 8 |
| wide | 64 | 262 → 115 | 2.30× [2.21–2.32] | 213 → 29 | 7.33× [7.30–7.40] | 6.96 | 8 → 1 |
| wide | 128 | 366 → 128 | 2.85× [2.76–2.86] | 313 → 44 | 7.20× [7.15–7.75] | 7.29 | 8 → 1 |
| wide | 256 | 598 → 240 | 2.49× [2.43–2.50] | 528 → 142 | 3.72× [3.71–3.74] | 4.93 | 8 → 1 |
| wide | 512 | 1209 → 1022 | 1.18× [1.18–1.18] | 1116 → 911 | 1.22× [1.22–1.23] | 2.06 | 8 → 1 |
| heads | 64 | 260 → 134 | 1.93× [1.91–1.96] | 213 → 52 | 4.08× [4.07–4.09] | 3.74 | 8 → 2 |
| heads | 128 | 367 → 167 | 2.21× [2.19–2.26] | 315 → 78 | 4.00× [3.93–4.06] | 3.82 | 8 → 2 |
| heads | 256 | 595 → 253 | 2.36× [2.35–2.37] | 530 → 157 | 3.38× [3.37–3.38] | 3.85 | 8 → 2 |
| heads | 512 | 1204 → 1107 | 1.09× [1.09–1.09] | 1118 → 993 | 1.12× [1.12–1.13] | 2.01 | 8 → 2 |
| attention | 64 | 229 → 190 | 1.23× [1.21–1.24] | 166 → 112 | 1.49× [1.48–1.49] | 1.45 | 6 → 4 |
| attention | 128 | 325 → 253 | 1.28× [1.27–1.29] | 255 → 175 | 1.46× [1.46–1.46] | 1.45 | 6 → 4 |
| attention | 256 | 515 → 393 | 1.30× [1.29–1.31] | 434 → 305 | 1.43× [1.42–1.43] | 1.46 | 6 → 4 |
| attention | 512 | 1148 → 1117 | 1.03× [1.03–1.03] | 1037 → 999 | 1.04× [1.04–1.04] | 1.38 | 6 → 4 |
| tree | 64 | 496 → 247 | 2.00× [1.95–2.01] | 431 → 123 | 3.51× [3.50–3.52] | 3.34 | 15 → 4 |
| tree | 128 | 698 → 309 | 2.25× [2.24–2.28] | 619 → 173 | 3.55× [3.53–3.59] | 3.53 | 15 → 4 |
| tree | 256 | 1134 → 524 | 2.17× [2.17–2.17] | 1035 → 378 | 2.73× [2.73–2.74] | 3.21 | 15 → 4 |
| tree | 512 | 2314 → 2103 | 1.10× [1.10–1.10] | 2174 → 1913 | 1.14× [1.13–1.14] | 1.95 | 15 → 4 |

**How to read it**

- Eight independent n = 64 products take 29 µs together and 213 µs one after another, so they are in
  flight at the same time. `chain`, which has nothing to run in parallel, stays at 1.00×.
- The gain shrinks at n = 512, where one product nearly fills the GPU.
- **Overlap can overstate parallel execution.** A command's start is stamped when the GPU's front end
  reaches it, so waiting for free compute units counts as running. `wide` at n = 512 has an overlap of
  2.06 but is only 1.22× faster. Use the GPU speedup to compare.
- Wall time gains less because it includes about 50 to 100 µs of recording, submitting and waiting.

**Checks**

- Without GPU timestamps the wall speedups are the same (`control-no-timestamps.csv`).
- With synchronization validation on, all 20 cases ran with no validation message and identical results
  (`validated.log`).
- The fork/join demo passes with both schedules. Its last two shapes go from 10 barriers to 3.

**Against the other GPUs** (`wide`, n = 64)

| GPU | GPU speedup | Wall speedup | Overlap |
|---|---:|---:|---:|
| RX 5700 | 7.33× | 2.30× | 6.96 |
| [RTX 3060](asja-rtx3060-2026-12-27.md) | 1.14× | 1.63× | 0.99 |
| [M3 Pro](bakir-m3pro-tomasulo-before-after-2026-12-21.md) | 1.59× | 1.13× | 0.86 |

**For Bakir's follow-up choice:** on AMD the levels already pay off, so finer buffer ranges, which
would let more commands share a level, could gain more there. The RTX 3060 shows no overlap to build
on in Vulkan, so a CUDA streams-and-events prototype should first show that two kernels overlap at all.

## Found along the way

- `scheduling_benchmark.cpp` did not compile with tracing off, which is the default, so a plain
  `cmake --build` of `main` failed. Fixed: without tracing it leaves the GPU-time columns empty.
- `elementwise_ops_test` failed on every Vulkan build: its mixed-device check called `add` on the
  second device, and Vulkan has no `add`. Fixed in the test, which now checks for the kernel first.
- MSVC at `/O2` compiles `v <= 0 ? 0 : v` so that it returns `-0` for `-0`. That hid one deliberate bug
  from the kernel source test, which is now compiled without optimization.
