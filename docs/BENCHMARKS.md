# Benchmarks: mensurflow against PyTorch

Measured 2026-12-31 on Apple M3 Pro, Darwin 27.2.1; PyTorch 2.16.0 (CPU threads: 5); mensurflow at 9818848 + uncommitted changes.

Regenerate with `make && uv run client/bench_report.py` (the tables are rewritten; the findings are written by hand).

## How it was measured

- **The same work on both sides.** `client/bench.cpp` and `client/bench.py` list the same cases with the same
  inputs: a hash of the element index, exact in float32, so both sides get identical values. Each of our calls
  has a one-call PyTorch counterpart (`dot`, `mm`, `addmm` with alpha, beta or a bias row), so neither side
  launches extra kernels. The *same result* column compares the sum of |values| of every output (1e-3 relative).
- **The same hardware.** Our `cpu` against torch `cpu`, `metal` against `mps`, `cuda` against `cuda`. Vulkan has
  no PyTorch backend: it is compared against `mps`, which runs on the same GPU through Metal.
- **Timing.** Inputs are made and moved to the device first. One call = run the case, then wait for the device
  (`synchronize`), so GPU work is counted to its end. Warm-up calls for at least 0.25 s (so the GPU has
  raised its clock), then 30 timed calls; the table shows the median wall time per call.
  *Streamed* is the other way a program runs: 20 calls queued back to back with one wait at the end,
  divided by 20 (median of 5 batches), so the GPU never waits for the host between calls.
- **Memory.** One run on its own, after emptying the allocator's cache: the most device memory the run held
  above its inputs. Ours: `DeviceStats::peak_bytes` (every buffer held, including ones freed into the reuse
  pool). PyTorch: live tensor bytes (`current_allocated_memory` after every op on MPS, `max_memory_allocated`
  on CUDA). Our CPU has no allocation counter, so CPU memory is not compared per case.
- **Auto-tuning first.** Before measuring, every size of every op was tuned on every device of ours with
  `--autotune --tune-method genetic --tune-seconds 60` (3 timed runs per point
  after a warm-up), and the winner stored in the tuning file, which the measured runs then read. One search
  stops after 60 s or 200 measured points, whichever comes first: small spaces (the CPU's 22 points)
  are searched completely, Vulkan gemm's 11,440 valid points are not, so its tiles are the best the search found, and the
  final check keeps the defaults if they are faster. PyTorch runs as it ships: its libraries (Accelerate/MKL,
  MPS, cuBLAS) choose their own kernels.

Tuning took 2 minutes in all. The cases call the ops with the device on auto (each runs
where its inputs are), and tuning an auto call searches every device, so the first pass searched all of
them and recorded the fastest device too; the passes for the other devices found every size done.

## Kernels

### Ours on `metal:0` against torch `mps`

| Case | Shape | Ours | PyTorch | Speed (torch time / ours) | Streamed: ours | Streamed: PyTorch | Streamed: speed | Ours: memory | PyTorch: memory | Same result |
|---|---|---|---|---|---|---|---|---|---|---|
| `dot` | 4096 | no kernel | 159 µs | — | — | 17.5 µs | — | — | 0 KB | — |
| `dot` | 1048576 | no kernel | 174 µs | — | — | 59.4 µs | — | — | 0 KB | — |
| `dot` | 16777216 | no kernel | 1.20 ms | — | — | 985 µs | — | — | 0 KB | — |
| `matmul` | 64x64x64 | 151 µs | 140 µs | 0.93× | 40.5 µs | 27.4 µs | 0.68× | 16 KB | 16 KB | yes |
| `matmul` | 256x256x256 | 164 µs | 160 µs | 0.98× | 55.4 µs | 40.9 µs | 0.74× | 256 KB | 256 KB | yes |
| `matmul` | 1024x1024x1024 | 786 µs | 775 µs | 0.99× | 586 µs | 559 µs | 0.95× | 4.0 MB | 4.0 MB | yes |
| `matmul` | 2048x2048x2048 | 4.40 ms | 4.37 ms | 0.99× | 4.24 ms | 4.18 ms | 0.99× | 16.0 MB | 16.0 MB | yes |
| `gemm_trans_b` | 1024x1024x1024 | 892 µs | 801 µs | 0.90× | 646 µs | 633 µs | 0.98× | 4.0 MB | 4.0 MB | yes |
| `gemm_alpha_beta` | 1024x1024x1024 | 869 µs | 795 µs | 0.91× | 602 µs | 571 µs | 0.95× | 4.0 MB | 4.0 MB | yes |
| `gemm_bias` | 1024x1024x1024 | 844 µs | 784 µs | 0.93× | 580 µs | 573 µs | 0.99× | 4.0 MB | 4.0 MB | yes |

### Ours on `vulkan:0` against torch `mps`

| Case | Shape | Ours | PyTorch | Speed (torch time / ours) | Streamed: ours | Streamed: PyTorch | Streamed: speed | Ours: memory | PyTorch: memory | Same result |
|---|---|---|---|---|---|---|---|---|---|---|
| `dot` | 4096 | 179 µs | 112 µs | 0.62× | 19.3 µs | 9.8 µs | 0.51× | 0 KB | 0 KB | yes |
| `dot` | 1048576 | 236 µs | 167 µs | 0.71× | 74.9 µs | 57.2 µs | 0.76× | 0 KB | 0 KB | yes |
| `dot` | 16777216 | 1.27 ms | 1.19 ms | 0.94× | 983 µs | 1.00 ms | **1.02×** | 39 KB | 0 KB | yes |
| `matmul` | 64x64x64 | 183 µs | 144 µs | 0.78× | 21.7 µs | 28.4 µs | **1.31×** | 16 KB | 16 KB | yes |
| `matmul` | 256x256x256 | 206 µs | 156 µs | 0.75× | 51.0 µs | 40.2 µs | 0.79× | 256 KB | 256 KB | yes |
| `matmul` | 1024x1024x1024 | 1.29 ms | 771 µs | 0.60× | 1.02 ms | 558 µs | 0.55× | 4.0 MB | 4.0 MB | yes |
| `matmul` | 2048x2048x2048 | 7.93 ms | 4.38 ms | 0.55× | 7.71 ms | 4.21 ms | 0.55× | 16.0 MB | 16.0 MB | yes |
| `gemm_trans_b` | 1024x1024x1024 | 1.33 ms | 845 µs | 0.64× | 1.07 ms | 633 µs | 0.59× | 4.0 MB | 4.0 MB | yes |
| `gemm_alpha_beta` | 1024x1024x1024 | 1.31 ms | 794 µs | 0.60× | 1.05 ms | 575 µs | 0.55× | 4.0 MB | 4.0 MB | yes |
| `gemm_bias` | 1024x1024x1024 | 1.30 ms | 779 µs | 0.60× | 1.03 ms | 565 µs | 0.55× | 4.0 MB | 4.0 MB | yes |

### Ours on `cpu` against torch `cpu`

| Case | Shape | Ours | PyTorch | Speed (torch time / ours) | Streamed: ours | Streamed: PyTorch | Streamed: speed | Same result |
|---|---|---|---|---|---|---|---|---|
| `dot` | 4096 | 0.6 µs | 1.5 µs | **2.50×** | 0.6 µs | 1.2 µs | **2.07×** | yes |
| `dot` | 1048576 | 36.0 µs | 13.8 µs | 0.38× | 36.2 µs | 13.5 µs | 0.37× | yes |
| `dot` | 16777216 | 1.25 ms | 1.30 ms | **1.04×** | 1.23 ms | 1.35 ms | **1.09×** | yes |
| `matmul` | 64x64x64 | 1.9 µs | 2.0 µs | **1.04×** | 1.9 µs | 1.7 µs | 0.88× | yes |
| `matmul` | 256x256x256 | 27.5 µs | 26.7 µs | 0.97× | 26.3 µs | 25.2 µs | 0.96× | yes |
| `matmul` | 1024x1024x1024 | 1.43 ms | 1.42 ms | 0.99× | 1.43 ms | 1.41 ms | 0.99× | yes |
| `matmul` | 2048x2048x2048 | 11.5 ms | 11.4 ms | 0.99× | 11.5 ms | 11.5 ms | 0.99× | yes |
| `gemm_trans_b` | 1024x1024x1024 | 1.45 ms | 1.44 ms | 0.99× | 1.46 ms | 1.45 ms | 0.99× | yes |
| `gemm_alpha_beta` | 1024x1024x1024 | 1.67 ms | 1.67 ms | 1.00× | 1.67 ms | 1.71 ms | **1.02×** | yes |
| `gemm_bias` | 1024x1024x1024 | 1.53 ms | 1.53 ms | **1.00×** | 1.56 ms | 1.57 ms | **1.00×** | yes |

## Programs

- `linear_stack`: four layers h = h·W + b of 1024×1024 (gemm with a bias row / `addmm`), each depending on the last.
- `attention`: 8 independent heads of softmax-free attention, (Q·Kᵀ/8)·V with seq 1024 and d 64.
- `matrix_power`: A⁸ of a 1024×1024 matrix by seven dependent matmuls.

### Ours on `metal:0` against torch `mps`

| Case | Shape | Ours | PyTorch | Speed (torch time / ours) | Streamed: ours | Streamed: PyTorch | Streamed: speed | Ours: memory | PyTorch: memory | Same result |
|---|---|---|---|---|---|---|---|---|---|---|
| `linear_stack` | 4 layers, 1024x1024 | 2.74 ms | 2.49 ms | 0.91× | 2.50 ms | 2.30 ms | 0.92× | 8.0 MB | 8.0 MB | yes |
| `attention` | 8 heads, seq 1024, d 64 | 1.57 ms | 1.44 ms | 0.92× | 940 µs | 1.21 ms | **1.29×** | 6.0 MB | 8.0 MB | yes |
| `matrix_power` | A^8, 1024x1024 | 4.18 ms | 4.10 ms | 0.98× | 3.94 ms | 3.89 ms | 0.99× | 8.0 MB | 8.0 MB | yes |

### Ours on `vulkan:0` against torch `mps`

| Case | Shape | Ours | PyTorch | Speed (torch time / ours) | Streamed: ours | Streamed: PyTorch | Streamed: speed | Ours: memory | PyTorch: memory | Same result |
|---|---|---|---|---|---|---|---|---|---|---|
| `linear_stack` | 4 layers, 1024x1024 | 4.37 ms | 2.48 ms | 0.57× | 4.12 ms | 2.29 ms | 0.56× | 8.0 MB | 8.0 MB | yes |
| `attention` | 8 heads, seq 1024, d 64 | 1.87 ms | 1.42 ms | 0.76× | 1.59 ms | 1.20 ms | 0.75× | 6.0 MB | 8.0 MB | yes |
| `matrix_power` | A^8, 1024x1024 | 7.35 ms | 4.08 ms | 0.55× | 7.16 ms | 3.91 ms | 0.55× | 8.0 MB | 8.0 MB | yes |

### Ours on `cpu` against torch `cpu`

| Case | Shape | Ours | PyTorch | Speed (torch time / ours) | Streamed: ours | Streamed: PyTorch | Streamed: speed | Same result |
|---|---|---|---|---|---|---|---|---|
| `linear_stack` | 4 layers, 1024x1024 | 6.98 ms | 7.11 ms | **1.02×** | 7.19 ms | 7.16 ms | 1.00× | yes |
| `attention` | 8 heads, seq 1024, d 64 | 2.49 ms | 2.41 ms | 0.97× | 2.51 ms | 2.44 ms | 0.97× | yes |
| `matrix_power` | A^8, 1024x1024 | 9.73 ms | 9.64 ms | 0.99× | 9.80 ms | 9.69 ms | 0.99× | yes |

## The best of each side

Per case, the fastest of our devices against the fastest PyTorch device. This is what a program gets when
it moves its data where the tuning file says (`matmul_device()` and friends).

| Case | Shape | Ours: best | PyTorch: best | Speed |
|---|---|---|---|---|
| `dot` | 4096 | 0.6 µs on `cpu` | 1.5 µs on `cpu` | **2.50×** |
| `dot` | 1048576 | 36.0 µs on `cpu` | 13.8 µs on `cpu` | 0.38× |
| `dot` | 16777216 | 1.25 ms on `cpu` | 1.19 ms on `mps` | 0.96× |
| `matmul` | 64x64x64 | 1.9 µs on `cpu` | 2.0 µs on `cpu` | **1.04×** |
| `matmul` | 256x256x256 | 27.5 µs on `cpu` | 26.7 µs on `cpu` | 0.97× |
| `matmul` | 1024x1024x1024 | 786 µs on `metal:0` | 771 µs on `mps` | 0.98× |
| `matmul` | 2048x2048x2048 | 4.40 ms on `metal:0` | 4.37 ms on `mps` | 0.99× |
| `gemm_trans_b` | 1024x1024x1024 | 892 µs on `metal:0` | 801 µs on `mps` | 0.90× |
| `gemm_alpha_beta` | 1024x1024x1024 | 869 µs on `metal:0` | 794 µs on `mps` | 0.91× |
| `gemm_bias` | 1024x1024x1024 | 844 µs on `metal:0` | 779 µs on `mps` | 0.92× |
| `linear_stack` | 4 layers, 1024x1024 | 2.74 ms on `metal:0` | 2.48 ms on `mps` | 0.90× |
| `attention` | 8 heads, seq 1024, d 64 | 1.57 ms on `metal:0` | 1.42 ms on `mps` | 0.90× |
| `matrix_power` | A^8, 1024x1024 | 4.18 ms on `metal:0` | 4.08 ms on `mps` | 0.98× |

## Process memory

The most resident memory each benchmark process reached (`getrusage`), including the runtime itself: the
C++ binary against the Python interpreter with PyTorch loaded. The inputs of the largest case (two 16 M-element
vectors, 128 MB) are part of both.

| Device | Ours | PyTorch |
|---|---|---|
| `metal:0` / `mps` | 458.8 MB | 1153.2 MB |
| `vulkan:0` / `mps` | 312.3 MB | 1155.8 MB |
| `cpu` / `cpu` | 313.8 MB | 1134.0 MB |

## What the tuning chose

The entries of `bench_tuning.txt` that the measured runs read (op | machine | user parameters | kernel
parameters | times: best and default).

```
dot | metal Apple M3 Pro | n=4096 unit=1 | no kernel | -
dot | vulkan Apple M3 Pro | n=4096 unit=1 | block=704 items=96 | best 160.3 us, default 170.5 us
dot | cpu Apple M3 Pro, 11 threads | n=4096 unit=1 | defaults | best 0.5 us, default 0.5 us
dot | auto Apple M3 Pro, 11 threads | n=4096 unit=1 | device=cpu | best 0.5 us, default inf us
dot | metal Apple M3 Pro | n=1048576 unit=1 | no kernel | -
dot | vulkan Apple M3 Pro | n=1048576 unit=1 | block=736 items=96 | best 234.0 us, default 250.1 us
dot | cpu Apple M3 Pro, 11 threads | n=1048576 unit=1 | defaults | best 34.2 us, default 34.2 us
dot | auto Apple M3 Pro, 11 threads | n=1048576 unit=1 | device=cpu | best 34.2 us, default inf us
dot | metal Apple M3 Pro | n=16777216 unit=1 | no kernel | -
dot | vulkan Apple M3 Pro | n=16777216 unit=1 | block=832 items=2 | best 1394.7 us, default 1416.1 us
dot | cpu Apple M3 Pro, 11 threads | n=16777216 unit=1 | defaults | best 1364.0 us, default 1364.0 us
dot | auto Apple M3 Pro, 11 threads | n=16777216 unit=1 | device=cpu | best 1364.0 us, default inf us
gemm | metal Apple M3 Pro | m=64 n=64 k=64 ta=0 tb=0 c=0 | defaults | best 192.2 us, default 192.2 us
gemm | vulkan Apple M3 Pro | m=64 n=64 k=64 ta=0 tb=0 c=0 | defaults | best 268.2 us, default 268.2 us
gemm | cpu Apple M3 Pro, 11 threads | m=64 n=64 k=64 ta=0 tb=0 c=0 | defaults | best 1.2 us, default 1.2 us
gemm | auto Apple M3 Pro, 11 threads | m=64 n=64 k=64 ta=0 tb=0 c=0 | device=cpu | best 1.2 us, default 192.2 us
gemm | metal Apple M3 Pro | m=256 n=256 k=256 ta=0 tb=0 c=0 | defaults | best 154.8 us, default 154.8 us
gemm | vulkan Apple M3 Pro | m=256 n=256 k=256 ta=0 tb=0 c=0 | defaults | best 257.9 us, default 257.9 us
gemm | cpu Apple M3 Pro, 11 threads | m=256 n=256 k=256 ta=0 tb=0 c=0 | defaults | best 26.6 us, default 26.6 us
gemm | auto Apple M3 Pro, 11 threads | m=256 n=256 k=256 ta=0 tb=0 c=0 | device=cpu | best 26.6 us, default 154.8 us
gemm | metal Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=0 c=0 | defaults | best 774.2 us, default 774.2 us
gemm | vulkan Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=0 c=0 | defaults | best 1311.8 us, default 1311.8 us
gemm | cpu Apple M3 Pro, 11 threads | m=1024 n=1024 k=1024 ta=0 tb=0 c=0 | defaults | best 1415.4 us, default 1415.4 us
gemm | auto Apple M3 Pro, 11 threads | m=1024 n=1024 k=1024 ta=0 tb=0 c=0 | device=metal:0 | best 774.2 us, default 774.2 us
gemm | metal Apple M3 Pro | m=2048 n=2048 k=2048 ta=0 tb=0 c=0 | defaults | best 4385.4 us, default 4385.4 us
gemm | vulkan Apple M3 Pro | m=2048 n=2048 k=2048 ta=0 tb=0 c=0 | defaults | best 7953.0 us, default 7953.0 us
gemm | cpu Apple M3 Pro, 11 threads | m=2048 n=2048 k=2048 ta=0 tb=0 c=0 | defaults | best 11430.7 us, default 11430.7 us
gemm | auto Apple M3 Pro, 11 threads | m=2048 n=2048 k=2048 ta=0 tb=0 c=0 | device=metal:0 | best 4385.4 us, default 4385.4 us
gemm | metal Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=1 c=0 | defaults | best 825.5 us, default 825.5 us
gemm | vulkan Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=1 c=0 | defaults | best 1338.0 us, default 1338.0 us
gemm | cpu Apple M3 Pro, 11 threads | m=1024 n=1024 k=1024 ta=0 tb=1 c=0 | defaults | best 1453.8 us, default 1453.8 us
gemm | auto Apple M3 Pro, 11 threads | m=1024 n=1024 k=1024 ta=0 tb=1 c=0 | device=metal:0 | best 825.5 us, default 825.5 us
gemm | metal Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=0 c=1 | defaults | best 851.3 us, default 851.3 us
gemm | vulkan Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=0 c=1 | bm=64 bn=64 bk=16 tm=8 tn=4 | best 1306.0 us, default 1309.7 us
gemm | cpu Apple M3 Pro, 11 threads | m=1024 n=1024 k=1024 ta=0 tb=0 c=1 | defaults | best 1547.6 us, default 1547.6 us
gemm | auto Apple M3 Pro, 11 threads | m=1024 n=1024 k=1024 ta=0 tb=0 c=1 | device=metal:0 | best 851.3 us, default 851.3 us
gemm | metal Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=0 c=2 | defaults | best 832.0 us, default 832.0 us
gemm | vulkan Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=0 c=2 | defaults | best 1302.0 us, default 1302.0 us
gemm | cpu Apple M3 Pro, 11 threads | m=1024 n=1024 k=1024 ta=0 tb=0 c=2 | defaults | best 1448.5 us, default 1448.5 us
gemm | auto Apple M3 Pro, 11 threads | m=1024 n=1024 k=1024 ta=0 tb=0 c=2 | device=metal:0 | best 832.0 us, default 832.0 us
gemm | metal Apple M3 Pro | m=1024 n=1024 k=64 ta=0 tb=1 c=0 | defaults | best 247.0 us, default 247.0 us
gemm | vulkan Apple M3 Pro | m=1024 n=1024 k=64 ta=0 tb=1 c=0 | defaults | best 369.0 us, default 369.0 us
gemm | cpu Apple M3 Pro, 11 threads | m=1024 n=1024 k=64 ta=0 tb=1 c=0 | defaults | best 185.4 us, default 185.4 us
gemm | auto Apple M3 Pro, 11 threads | m=1024 n=1024 k=64 ta=0 tb=1 c=0 | device=cpu | best 185.4 us, default 247.0 us
gemm | metal Apple M3 Pro | m=1024 n=64 k=1024 ta=0 tb=0 c=0 | defaults | best 270.0 us, default 270.0 us
gemm | vulkan Apple M3 Pro | m=1024 n=64 k=1024 ta=0 tb=0 c=0 | bm=32 bn=16 bk=16 tm=4 tn=4 | best 319.8 us, default 352.3 us
gemm | cpu Apple M3 Pro, 11 threads | m=1024 n=64 k=1024 ta=0 tb=0 c=0 | defaults | best 124.0 us, default 124.0 us
gemm | auto Apple M3 Pro, 11 threads | m=1024 n=64 k=1024 ta=0 tb=0 c=0 | device=cpu | best 124.0 us, default 270.0 us
```

## Findings

<!-- findings -->
Against the previous version of the library (`main`): see [BENCHMARKS_VS_OLD.md](BENCHMARKS_VS_OLD.md).

**In short: on the CPU we now match or beat PyTorch in every case but `dot` at 1 M elements, on Metal we're
within 1–10%, and our Vulkan shader runs at 55–76% of MPS.** Every case computes the same numbers on both sides
(the *Same result* column). Our process uses about 1/3 of the memory.

**What changed since the first run** (ours against PyTorch, waiting after each call; > 1 means we're faster):

| Case | First run | Now | Why |
|---|---|---|---|
| CPU matmul 1024³ / 2048³ | 0.10× / 0.10× | 0.99× / 0.99× | gemm runs on the system BLAS (Accelerate; OpenBLAS on Linux) when no CPU mode is set |
| CPU matmul 64³ | 0.08× | **1.04×** | that, plus a call costs less: 4.1 µs → 1.9 µs (below) |
| CPU `dot` 4096 | 0.67× | **2.50×** | 2.3 µs → 0.6 µs per call (below) |
| Metal `gemm_bias` / `linear_stack` | 0.67× / 0.65× | 0.93× / 0.91× | the bias row is copied in 1 + log2(m) blits instead of m |
| Vulkan matmul 2048³ | 10.7 ms (0.42×) | 7.9 ms (0.55×) | double-buffered shared memory, `vec4` loads and reads, 8 × 4 micro-tiles, no bounds checks on aligned sizes |
| Vulkan `attention` | 0.58× | 0.76× | the same |

1. **A call costs a third of what it did.** A profile of small calls showed most of their time outside the kernels:
   `cpu_threads()` and `cpu_name()` asked the OS (a `sysctl` each) on every op, and every call allocated its
   parameter lists, its tuning key's strings and its parsed tuning values. Now the CPU is detected once, the
   parameter tables are fixed arrays over constant value lists, and the tuning file keeps each device's machine
   name and each entry's parsed values. A `dot` of 4096 elements went from 2.3 to 0.6 µs, and a 64³ matmul from
   4.1 to 1.9 µs (PyTorch: 1.5 and 2.0 µs).
2. **Our own CPU GEMM is tiled now, 3.4× faster.** It's the kernel a call gets when it sets `threads` or `simd`,
   and the default where the build has no BLAS (Windows). It cuts out into 64 × 128 tiles shared by the threads
   (dynamic scheduling, so the fast and slow cores of a hybrid CPU both stay busy), packs each block of A and B
   into contiguous panels, and keeps a 4 × 16 block of results in registers. On this M3 Pro: 144 → 497 GFLOP/s
   at 2048³ (Accelerate: about 1.5 TFLOP/s, on the AMX unit no plain loop can use). It isn't in the tables above,
   because the default is the BLAS.
3. **Metal is at parity because both sides call MPS.** The 1–10% left is our encoding and the C copy before a
   gemm with beta. Streamed, Metal `attention` is **1.29× faster than PyTorch**: its 8 independent heads go to
   the GPU together, and the pool hands each head's freed score matrix to the next.
4. **Vulkan: 2.2 TFLOP/s at 2048³ against MPS's 3.9.** Larger tiles were all slower; 8 × 8 micro-tiles spill out of
   registers. MPS uses Apple's simdgroup matrix instructions, which MoltenVK doesn't expose to Vulkan, so the rest
   of the gap needs `VK_KHR_cooperative_matrix` on a driver that has it (NVIDIA, AMD, Intel).
5. **`dot` at 1 M elements is still 2.6× slower than PyTorch** (36 against 13.8 µs), with its 8 MB in cache.
   Neither 32 independent sums per thread, nor four streams, nor `simdlen`, nor clang's interleave hint made our
   OpenMP loop faster in an A/B test, so it stays as it is. At 16 M elements, bound by memory, we're level
   (1.04×), and at 4096 elements 2.5× faster.
6. **Memory:** the device peaks are equal, except `attention` (6 against 8 MB). The process: 300–460 MB against
   1.0–1.15 GB.

Noise: medians of 30 calls after 0.25 s of warm-up. A system process (XProtect) used a whole core during these
runs; ratios within ±5% are run-to-run variation.


