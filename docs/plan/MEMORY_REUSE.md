# Memory reuse: pools on every backend, then planned buffers

Status (2026-12-27): steps 1–4 done (see "Results" at the end). Step 3 (CUDA) is written but not yet
built or measured on an NVIDIA GPU. Step 5 is analysed, not executed at run time, on purpose (see
"Step 5" below).

## Why

Measured on an M3 Pro (2026-12-27):

| | fresh allocation | from a pool |
|---|---|---|
| CPU `malloc` | 1–3 µs | 0.15 µs |
| Metal `newBufferWithLength` | 5–10 µs | (no pool yet) |
| Vulkan `vkAllocateMemory` | 7–15 µs | 0.24 µs |

The allocation call is the small part. New memory has no physical pages yet: the first write faults
every page in and the OS zeroes it, about 25 µs per MiB. Allocate-and-first-write against a write
into reused memory: Vulkan 1 MiB 99 µs vs 17.5 µs (5.7x), 16 MiB 1.06 ms vs 0.52 ms (2.0x), 64 MiB
4.5 ms vs 2.9 ms (1.5x); Metal 64 MiB 12.9 ms vs 4.9 ms.

What each backend did before this plan:

| Backend | Allocator | Reuse |
|---|---|---|
| CPU | `cpu::allocate_buffer` (`src/backends/cpu/buffer_cache.hpp`) | blocks ≥ 256 KiB, size classes at most 1/8 larger |
| Vulkan | `vk::MemoryPool` (`src/backends/vulkan/core/memory.cpp`) | all sizes, power-of-two / 2 MiB buckets, `last_use` + renaming |
| Metal | `newBufferWithLength` per tensor | none |
| CUDA | `cudaMalloc` / `cudaFree` per tensor | none, and `cudaFree` synchronizes the whole device |

## Buffers as registers

The analogy with register allocation holds:

| Compiler | Here |
|---|---|
| virtual register | a tensor |
| live range | from the op that writes it to the last GPU command that reads it |
| interference | two tensors alive at the same time cannot share a buffer |
| physical register | a `VkBuffer` / `MTLBuffer` |
| register class | a byte-size group (not a shape: `[1024, 4]` and `[4, 1024]` can share) |
| chromatic number | the fewest buffers a group needs |

A program recorded once, top to bottom, gives an interval graph: each live range is one interval.
Interval graphs are perfect, so the chromatic number is the largest number of intervals overlapping
at one point, and greedy colouring in order of start points (linear scan) reaches it exactly:

```
for each size group:
    sort tensors by start
    free = []; active = min-heap by end
    for t in order:
        while active.top.end < t.start: free.push(active.pop().buffer)
        buffer = free.pop() if free else new_buffer()
        active.push(t.end, buffer)
```

An eager free list does the same thing online, so a pool already reaches the minimum number of
buffers for a program run as written. A planner adds three things a pool cannot:

1. **GPU live ranges.** The host frees a tensor once the last op reading it is queued; the GPU may
   not have run it. Liveness has to be measured in GPU order (`last_use` on Vulkan).
2. **Buffers against parallelism.** In `h_i = x W_i; y_i = h_i V_i` written head by head, one buffer
   serves every `h_i` but chains them through WAR hazards (8 levels); four buffers let them run in
   one level (2 levels). Register allocation and instruction scheduling have the same conflict. The
   Vulkan pool's renaming cap (8 per bucket) is a fixed answer; a planner can colour the graph whose
   interference also includes "same dependency level" and pick the trade-off per program.
3. **Peak memory.** Buckets waste up to 2x (a 1.1 MiB tensor takes 2 MiB). Offsets inside one arena
   ("greedy by size", TFLite) remove it; that problem is NP-hard but the heuristics work well.

## Steps

1. **Counters on every backend.** `memory_stats(Device)` returns tensor allocations, how many needed
   a new driver allocation and how many were reused, live and peak tensor bytes, and bytes held by
   the driver and by the cache. The Programs page shows them per run.
2. **A Metal pool.** Freed `MTLBuffer`s go to a per-size-class list and are handed out again. Size
   classes as on the CPU (at most 1/8 larger) so little is wasted. Safe without `last_use` because
   every Metal kernel today commits and waits; if Metal becomes asynchronous, add `last_use` as on
   Vulkan. Capped cache, given back on allocation failure.
3. **A CUDA pool.** `cudaMallocAsync` / `cudaFreeAsync` on the stream with a pool whose release
   threshold is unlimited: CUDA pools and orders by stream itself, and frees stop synchronizing the
   device. To be measured on an RTX 3060.
4. **A liveness analyser.** Record one iteration (size, creating op, last GPU use, level per tensor),
   run linear scan per size group, report minimum buffers / buffers used / peak memory with and
   without the parallelism constraint, and draw the live ranges per group on the Programs page.
5. **Planned memory (optional).** With the plan from step 4, later iterations allocate nothing: every
   tensor gets a slot in one arena. The base for capturing a whole iteration as one reused command
   buffer.

## Expected effect

| Where | Expected | Why |
|---|---|---|
| Vulkan, today's programs | ~0–2% | already pooled; a hit costs 0.24 µs |
| Vulkan, memory | −20 to −50% peak with arena planning | bucket waste, renamed buffers |
| Metal, small ops (n ≤ 256) | 10–30% | 5–10 µs allocation per op against 20–50 µs kernels |
| Metal, large elementwise | up to ~1.5–2.5x | zeroing fresh pages is a large part of a memory-bound op |
| CUDA, training loop | likely 1.5–3x on small ops | `cudaFree` stalls the device on every freed tensor |

Metal and CUDA figures are estimates from the measurements above; steps 1–3 measure them.

## Results (steps 1 and 2, M3 Pro, 2026-12-27)

**Counters.** `memory_stats(Device)` / `reset_memory_stats(Device)` (`include/mensurflow/device.hpp`),
kept by `detail::MemoryCounters` (`src/backends/memory_counters.hpp`) in the CPU, Metal and Vulkan
backends; CUDA still reports zeros (step 3). Every traced program on the Programs page now shows
tensor allocations, how many were reused, new driver allocations and peak tensor MiB.

| Program (20 iterations) | Device | Tensor allocations | Reused | New driver allocations | Peak |
|---|---|---:|---:|---:|---:|
| `gpu_chain` | vulkan:0 | 100 | 95 | 5 | 2.46 MiB |
| `gpu_chain` | metal:0 | 100 | 95 | 5 | 2.46 MiB |
| `explicit_branches` | vulkan:0 | 188 | 171 | 17 | 1.62 MiB |
| `explicit_branches` | metal:0 | 188 | 174 | 14 | 1.62 MiB |
| `mlp` | cpu:0 | 682 | 266 | 416 | 12.32 MiB |

New driver allocations settle at the program's live set (5 for `gpu_chain`), which is the interval
colouring bound. On the CPU, blocks under 256 KiB go to `malloc`, which reuses them itself but is
counted as new here.

**Metal pool.** `MetalPool` in `src/backends/metal/backend.mm`; `MENSURFLOW_METAL_CACHE_MB=0` turns it
off. Median per call, mean of two runs each, pool off against on:

| Op | Size | Off | On | Speedup |
|---|---|---:|---:|---:|
| add | 4,096 floats | 160.7 µs | 132.1 µs | 1.22x |
| add | 0.25 MiB | 163.9 µs | 129.9 µs | 1.26x |
| add | 4 MiB | 405.8 µs | 240.8 µs | 1.69x |
| add | 16 MiB | 944.9 µs | 541.5 µs | 1.75x |
| add | 64 MiB | 2,978 µs | 1,741 µs | 1.71x |
| matmul | 64 | 140.5 µs | 117.8 µs | 1.19x |
| matmul | 128 | 134.0 µs | 122.6 µs | 1.09x |
| matmul | 256 | 150.8 µs | 132.7 µs | 1.14x |
| matmul | 512 | 247.4 µs | 217.2 µs | 1.14x |
| matmul | 1024 | 921.7 µs | 787.8 µs | 1.17x |
| 8 chained matmuls | 64 | 1,023 µs | 962 µs | 1.06x |
| 8 chained matmuls | 256 | 1,232 µs | 1,090 µs | 1.13x |

As expected: small ops gain the 5–20 µs of `newBufferWithLength`; large elementwise ops gain most
(1.7x) because the output's pages no longer fault in and get zeroed on every call.

## Results (steps 3 and 4, 2026-12-27)

**CUDA pool** (`CudaMemory` in `src/backends/cuda/backend.cpp`). Tensors come from
`cudaMallocAsync` / `cudaFreeAsync` on the device's stream, from the default memory pool with
`cudaMemPoolAttrReleaseThreshold` set to `UINT64_MAX`, so freed memory stays in the pool and frees no
longer synchronize the device. Reuse is counted by whether the pool's reserved memory grew; cached
bytes are reserved minus used. Falls back to `cudaMalloc` / `cudaFree` when the device has no memory
pools or with `MENSURFLOW_CUDA_POOL=0`. Tensors that outlive the backend free with `cudaFree`, not on a
destroyed stream. Checked only against stub headers on macOS: **build and measure it on the RTX 3060**
(`memory_stats_test`, then a program with `MENSURFLOW_CUDA_POOL=0` against the default).

**Liveness analyser** (`include/mensurflow/memory_plan.hpp`, `src/core/memory_plan.cpp`).
`begin_memory_recording(device)` / `end_memory_recording()` record every tensor allocation and free on a
device, hooked into `detail::Storage`, so every backend is covered. `plan_memory(events)` builds the live
intervals and returns: the fewest buffers per byte-size group (linear scan), the bytes with no reuse,
with per-size buffers, in one arena (greedy by size, 256-byte offsets) and the peak alive. Every traced
program on the Programs page now has a **Memory** panel: the numbers, a lane per buffer with a bar per
tensor in it, the arena layout (time across, offset down), and a table per size group.

| Program (5 iterations) | Device | Tensors | Buffers needed | Pool's new allocations | No reuse | Per-size buffers | One arena | Peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gpu_chain` | vulkan:0 | 25 | 5 | 5 | 12.29 MiB | 2.46 MiB | 2.46 MiB | 2.46 MiB |
| `explicit_branches` | vulkan:0 | 53 | 14 | 17 | 7.34 MiB | 1.62 MiB | 1.62 MiB | 1.62 MiB |
| `explicit_branches` | metal:0 | 53 | 14 | 14 | 7.34 MiB | 1.62 MiB | 1.62 MiB | 1.62 MiB |
| `mlp` | cpu:0 | 172 | 27 | 116 | 80.22 MiB | 16.95 MiB | 12.57 MiB | 12.32 MiB |

- The Metal pool reaches the planner's minimum (14 = 14): an online free list is optimal for these
  programs, as the interval-colouring argument predicts.
- Vulkan uses 3 buffers more (17): those are renamed buffers, extra memory spent so independent heads
  stay in one dependency level. That is the register-count / parallelism trade-off made visible.
- The CPU counts 116 new allocations against 27 needed because blocks under 256 KiB go to `malloc`,
  which reuses them internally but is counted as new.
- One arena needs 26% less than per-size buffers for `mlp` (12.6 vs 17.0 MiB) and comes within 2% of
  the peak, the lower bound.

Not done in step 4: colouring with the parallelism constraint ("same dependency level interferes").
It needs each tensor's level from the Vulkan stream; until then the Vulkan row above shows what
renaming costs.

## Step 5: why the arena is analysed but not executed

Planned memory would give every tensor a fixed offset in one block, so later iterations allocate
nothing. The measurements show the pools already get there for time: after the first iteration a
program asks the driver for nothing new (5 driver allocations for `gpu_chain`, all in iteration one),
and a pool hit costs 0.24 µs. What an arena adds is memory: 26% for `mlp` on the CPU, about 0% for the
GPU demos. Executing it means tensors that start partway into a shared buffer, which every kernel
then has to accept as an offset; the Metal MPSGraph path copies such views first
(`buffer_at_origin`), so it would get slower, not faster. Worth doing only when a model runs into the
memory limit; the plan above (`MemoryInterval::offset`) is already the layout to use then.
