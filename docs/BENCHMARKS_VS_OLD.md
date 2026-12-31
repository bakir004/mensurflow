# Rewrite against the previous version (`main`)

Measured 2026-12-30 on an Apple M3 Pro (macOS 27.2): the old library at `main` `7f8f676` (Release) and the
rewrite with its default settings and no tuning file. Both run the same harness, [`vs_old/vs.cpp`](vs_old/vs.cpp),
alternating between the two libraries so the machine's state affects both equally.

- **Wait per call:** the median of 30 calls, each followed by a wait for the device, after 0.25 s of warm-up.
- **Streamed:** 20 calls queued and one wait at the end, the median of 5 batches, divided by 20.
- **Ratio:** old ÷ new, so above 1 means the rewrite is faster. Differences under ±5% are noise.

Build and run it (zsh: `${=FW}` splits the framework list):

```sh
FW="-framework Foundation -framework Metal -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph -framework Accelerate"
LIBS="-I/opt/homebrew/opt/libomp/include -L/opt/homebrew/opt/libomp/lib -lomp -L/opt/homebrew/lib -lvulkan"
c++ -std=c++20 -O2 -DOLD -DNDEBUG -DMENSURFLOW_ENABLE_TRACING -I../PRS/include docs/vs_old/vs.cpp ../PRS/build/libmensurflow.a ${=LIBS} ${=FW} -o vs_old
c++ -std=c++20 -O2 -Iinclude docs/vs_old/vs.cpp build/libmensurflow.a ${=LIBS} ${=FW} -o vs_new
./vs_old metal:0; ./vs_new metal:0   # prints: case, wait µs, streamed µs
```

## Metal (`metal:0`)

| Case | Old, wait (µs) | New, wait (µs) | Ratio | Old, streamed (µs) | New, streamed (µs) | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| dot 4096 | 173.5 | no kernel | | 146.2 | no kernel | |
| dot 1048576 | 219.0 | no kernel | | 202.1 | no kernel | |
| dot 16777216 | 1270.8 | no kernel | | 1235.7 | no kernel | |
| matmul 64 | 134.0 | 153.0 | 0.88× | 121.5 | 38.5 | **3.16×** |
| matmul 256 | 163.5 | 164.8 | 0.99× | 147.1 | 52.8 | **2.79×** |
| matmul 1024 | 880.2 | 777.2 | **1.13×** | 865.6 | 567.6 | **1.53×** |
| matmul 2048 | 5282.5 | 4334.7 | **1.22×** | 5349.6 | 4202.5 | **1.27×** |
| gemm_trans_b 1024 | 6180.7 | 805.3 | **7.68×** | 6435.0 | 641.5 | **10.03×** |
| gemm_alpha_beta 1024 | 13148.2 | 802.2 | **16.39×** | 13037.7 | 643.0 | **20.28×** |
| matrix_power A^8 1024 | 6067.2 | 4140.1 | **1.47×** | 6098.7 | 3963.3 | **1.54×** |
| attention 8 heads | 6429.7 | 1538.8 | **4.18×** | 6455.8 | 910.6 | **7.09×** |

## Vulkan (`vulkan:0`)

| Case | Old, wait (µs) | New, wait (µs) | Ratio | Old, streamed (µs) | New, streamed (µs) | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| dot 4096 | 138.9 | 188.6 | 0.74× | 18.2 | 37.3 | 0.49× |
| dot 1048576 | 188.0 | 226.5 | 0.83× | 72.6 | 70.3 | 1.03× |
| dot 16777216 | 1232.5 | 1281.5 | 0.96× | 1011.9 | 1048.9 | 0.96× |
| matmul 64 | 161.3 | 180.1 | 0.90× | 22.8 | 24.1 | 0.95× |
| matmul 256 | 197.8 | 213.0 | 0.93× | 57.3 | 52.8 | **1.09×** |
| matmul 1024 | 1645.0 | 1286.0 | **1.28×** | 1402.2 | 1022.5 | **1.37×** |
| matmul 2048 | 11242.9 | 7914.9 | **1.42×** | 11207.4 | 7714.1 | **1.45×** |
| gemm_trans_b 1024 | 1606.2 | 1329.9 | **1.21×** | 1379.5 | 1070.6 | **1.29×** |
| gemm_alpha_beta 1024 | 1673.1 | 1318.1 | **1.27×** | 1424.1 | 1047.8 | **1.36×** |
| matrix_power A^8 1024 | 9891.6 | 7354.0 | **1.35×** | 9841.5 | 7162.1 | **1.37×** |
| attention 8 heads | 3202.5 | 2105.3 | **1.52×** | 3163.6 | 1806.5 | **1.75×** |

## CPU (`cpu`)

| Case | Old, wait (µs) | New, wait (µs) | Ratio | Old, streamed (µs) | New, streamed (µs) | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| dot 4096 | 3.4 | 0.6 | **5.67×** | 3.4 | 0.6 | **5.67×** |
| dot 1048576 | 204.3 | 35.8 | **5.71×** | 205.6 | 35.8 | **5.74×** |
| dot 16777216 | 2092.7 | 1249.7 | **1.67×** | 2027.8 | 1262.4 | **1.61×** |
| matmul 64 | 7.8 | 1.5 | **5.20×** | 7.8 | 1.5 | **5.20×** |
| matmul 256 | 79.8 | 27.4 | **2.91×** | 81.3 | 26.2 | **3.10×** |
| matmul 1024 | 3423.6 | 1428.4 | **2.40×** | 3373.9 | 1419.6 | **2.38×** |
| matmul 2048 | 24674.2 | 11991.2 | **2.06×** | 24360.6 | 11488.7 | **2.12×** |
| gemm_trans_b 1024 | 3181.8 | 1459.4 | **2.18×** | 3450.0 | 1464.8 | **2.36×** |
| gemm_alpha_beta 1024 | 4387.9 | 1512.8 | **2.90×** | 4492.9 | 1520.0 | **2.96×** |
| matrix_power A^8 1024 | 22188.4 | 9689.0 | **2.29×** | 22262.7 | 9741.7 | **2.29×** |
| attention 8 heads | 4229.0 | 2280.5 | **1.85×** | 4332.5 | 2294.0 | **1.89×** |
## What it shows

1. **Metal gains the most** (gemm with a transposed B 7.7×, with alpha and beta 16×, attention 4.2×). The old
   library ran its own Metal GEMM, which first copied a transposed or scaled operand into a packed layout; MPS
   reads transposes and scales in place. Plain large matmuls gain only 13–22%.
2. **Streaming is where the new runtime shows.** On Metal a 64³ matmul goes from 122 to 39 µs streamed and
   attention is 7.1× faster: independent calls go to the GPU together and buffers are reused. In the old
   library, queuing 20 calls cost about the same as waiting after each one.
3. **Vulkan large matrices are 1.3–1.45× faster**, from the rewritten shader (double-buffered shared memory,
   `vec4` loads, 8 × 4 micro-tiles, the `ALIGNED` path).
4. **Small Vulkan calls regressed:** 10–35% slower when waiting per call, and a streamed `dot` of 4096 elements
   went from 18 to 37 µs. Tracking every buffer a command reads and writes (for the scheduler and the pool)
   costs a few microseconds per call; the old Vulkan path skipped that.
5. **Metal has no `dot` now.** The old library had its own reduction kernel; MPS has none worth using.
6. **CPU is 2–6× faster everywhere:** GEMM runs on the system BLAS (Accelerate here), small calls cost less
   (`dot` 4096: 3.4 → 0.6 µs), and `dot` at 1 M elements is 5.7× faster.

Not measured: memory and CUDA (no NVIDIA GPU here).
