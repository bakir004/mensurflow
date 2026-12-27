# Memory reuse and buffer colouring: what we gained (Bakir, M3 Pro, 2026-12-27)

Report on the work in [`docs/plan/MEMORY_REUSE.md`](../plan/MEMORY_REUSE.md): treating GPU buffers like
registers, colouring tensor lifetimes to find the fewest buffers a program needs, and pooling memory on
every backend.

## Summary

| Question | Answer |
|---|---|
| Did colouring reduce the number of buffers our programs use? | **No, because the pools were already at the minimum.** The Metal pool allocates exactly the number the colouring proves necessary (14 = 14); Vulkan allocates 3 more on purpose (renaming for parallelism). |
| How much memory does buffer reuse save? | **78–84%** against giving every tensor its own memory (e.g. `mlp`: 80.2 MiB → 12.6 MiB). |
| How much memory would one arena save over per-size buffers? | **0% on the GPU demos, 26% on `mlp`** (17.0 → 12.6 MiB), within 2% of the theoretical minimum. |
| Where did speed come from? | **The new Metal pool:** 1.2–1.75x on elementwise ops, 1.1–1.2x on matmul. The colouring itself is an analysis and adds no speed. Vulkan and the CPU were already pooled. |
| CUDA? | Pool written (`cudaMallocAsync`), **not yet built or measured** (no NVIDIA GPU here). |

## Machine and build

| | |
|---|---|
| Machine | MacBook Pro, Apple M3 Pro (11 CPU cores, unified memory) |
| OS | macOS 27.2.1 |
| GPU backends | Metal; Vulkan through MoltenVK |
| Commit | `0b9e9e6` plus the uncommitted memory-reuse work (steps 1–4 of the plan) |
| Tests | 67 / 67 passed |

## 1. What allocating costs

Measured with a small probe (median of repeated allocations; "first write" = upload into the new buffer
and wait):

| | Fresh allocation | From a pool |
|---|---:|---:|
| CPU `malloc` | 1–3 µs | 0.15 µs |
| Metal `newBufferWithLength` | 5–10 µs | (no pool before this work) |
| Vulkan `vkAllocateMemory` | 7–15 µs | 0.24 µs |

| Allocate + first write | Fresh memory | Reused memory | Ratio |
|---|---:|---:|---:|
| Vulkan, 1 MiB | 99 µs | 17.5 µs | 5.7x |
| Vulkan, 16 MiB | 1,059 µs | 517 µs | 2.0x |
| Vulkan, 64 MiB | 4,531 µs | 2,937 µs | 1.5x |
| Metal, 64 MiB | 12,871 µs | 4,908 µs | 2.6x |

The allocation call is the small part. Fresh memory has no physical pages; the first write faults them in
and the OS zeroes them (about 25 µs per MiB). Reuse avoids both.

## 2. The colouring: buffers needed against buffers used

Each tensor is a live interval (allocation → free, host order). Tensors of the same byte size can share a
buffer when their intervals never overlap; the fewest buffers is the largest number alive at once, found
exactly by linear scan because lifetimes form an interval graph (`plan_memory`,
`include/mensurflow/memory_plan.hpp`). Recorded on the Programs page, 5 iterations each:

| Program | Device | Tensors | Buffers needed (colouring) | New driver allocations (pool) |
|---|---|---:|---:|---:|
| `gpu_chain` | vulkan:0 | 25 | 5 | 5 |
| `explicit_branches` | metal:0 | 53 | 14 | **14** |
| `explicit_branches` | vulkan:0 | 53 | 14 | 17 |
| `mlp` | cpu:0 | 172 | 27 | 116 |

- **Metal and `gpu_chain`: the pool hits the minimum.** A free list hands a freed buffer to the next
  tensor of its size, which is greedy colouring in order of start points: optimal for straight-line
  programs. A planner cannot use fewer buffers.
- **Vulkan: 3 above the minimum, on purpose.** The pool renames a buffer that the batch being recorded
  still uses, so independent heads land in one dependency level instead of waiting on each other (WAR
  hazards). The 3 extra buffers are what that parallelism costs in memory, the same trade-off as physical
  registers against out-of-order execution.
- **CPU: 116 against 27 is a counting artefact.** Blocks under 256 KiB go to `malloc`, which reuses them
  internally but is counted as a new allocation.

## 3. Memory saved

| Program | Device | No reuse | Per-size buffers | One arena | Peak alive (lower bound) | Saved by reuse |
|---|---|---:|---:|---:|---:|---:|
| `gpu_chain` | vulkan:0 | 12.29 MiB | 2.46 MiB | 2.46 MiB | 2.46 MiB | **−80%** |
| `explicit_branches` | vulkan:0 / metal:0 | 7.34 MiB | 1.62 MiB | 1.62 MiB | 1.62 MiB | **−78%** |
| `mlp` | cpu:0 | 80.22 MiB | 16.95 MiB | 12.57 MiB | 12.32 MiB | **−79% / −84%** |

- Reusing buffers per size cuts memory to about a fifth of "every tensor its own memory".
- An arena (every tensor at a byte offset of one block, largest first) also lets different sizes share
  space. That only matters when sizes vary: `mlp` drops another 26% (17.0 → 12.6 MiB) and lands 2% above
  the lower bound; the GPU demos repeat a few sizes, so the arena gains nothing there.

## 4. Speed

The colouring is analysis; the speed came from the pools.

**Metal pool** (new; before it every tensor got a new `MTLBuffer`). Median per call, mean of two runs,
`MENSURFLOW_METAL_CACHE_MB=0` (off) against the default (on):

| Op | Size | Off | On | Speedup |
|---|---|---:|---:|---:|
| add | 4,096 floats | 160.7 µs | 132.1 µs | 1.22x |
| add | 0.25 MiB | 163.9 µs | 129.9 µs | 1.26x |
| add | 4 MiB | 405.8 µs | 240.8 µs | 1.69x |
| add | 16 MiB | 944.9 µs | 541.5 µs | 1.75x |
| add | 64 MiB | 2,978 µs | 1,741 µs | 1.71x |
| matmul | 64 x 64 | 140.5 µs | 117.8 µs | 1.19x |
| matmul | 256 x 256 | 150.8 µs | 132.7 µs | 1.14x |
| matmul | 1024 x 1024 | 921.7 µs | 787.8 µs | 1.17x |
| 8 chained matmuls | 256 x 256 | 1,232 µs | 1,090 µs | 1.13x |

- Small ops save the 5–20 µs of creating a buffer.
- Large elementwise ops save most (1.7x): they are memory-bound, and zeroing a fresh output's pages
  roughly doubled the bytes touched.
- Matmul does far more arithmetic than it writes, so the zeroing is a smaller share.

**Vulkan and CPU:** unchanged; both were already pooled (a Vulkan pool hit costs 0.24 µs).

## 5. What this work delivered

1. **Measurement:** `memory_stats(Device)` on CPU, Metal, Vulkan (and CUDA once built), and on the
   Programs page: tensor allocations, reused, new driver allocations, peak MiB.
2. **A Metal pool:** the speedups in section 4.
3. **A CUDA pool:** stream-ordered, no device-wide stall on free; to be measured on an RTX 3060.
4. **The colouring as a tool:** `plan_memory` and the Memory panel prove how many buffers a program needs,
   show where renaming spends memory, and give the arena layout if memory ever becomes the limit.

What it did not do: make the Vulkan or CPU paths faster, or cut buffers below what the pools already use.
The planned arena is computed but not executed: it would save memory only (26% on `mlp`) and would slow
Metal down (views at an offset get copied before MPSGraph runs), so it waits until a model hits the memory
limit.

## Reproduce

```sh
cmake --build build -j
ctest --test-dir build -R 'memory_(stats|plan)_test'
./build/observability/observe program --name explicit_branches --device metal:0 --iterations 5   # memory_plan + metrics in the JSON
MENSURFLOW_METAL_CACHE_MB=0 <program>   # Metal pool off, for the before numbers
```

Or open the dashboard (`observability/.venv/bin/python observability/serve.py`), pick a program on the
Programs page, press Trace and read the Memory panel.
