# GPU command scheduling: the contract

Status, 2026-12-20: implemented for Vulkan (`src/backends/vulkan/core/stream.{hpp,cpp}`,
`memory.{hpp,cpp}`). This document is the weekly plan's scheduling deliverable (Bakir). It states
what a kernel promises, what the stream guarantees, and how barriers are placed.

## 1. What a command declares

Every command the stream records says which memory it touches and how:

| Command | Ranges | Access |
|---|---|---|
| dispatch (`launch`) | every bound buffer, whole | `Access::Read`, `Write` or `ReadWrite` per binding (`vk::in`, `out`, `inout`) |
| `fill_zero` | `[offset, offset + bytes)` of the destination | write |
| `copy` (GPU → GPU) | source range, destination range | read, write |
| upload (`copy_h2d` via staging) | destination range | write (the staging buffer is private to the command) |
| readback (`copy_d2h` via staging) | source range | read |

**The kernel author's promise:** a binding that the shader writes is `out` or `inout`. A binding
declared `in` but written by the shader is a data race the scheduler cannot see.

A dispatch is given whole-buffer ranges because shaders index through push-constant offsets
that the stream cannot read. Two tensors that are views of one allocation therefore always
conflict. That is conservative, and correct for aliasing.

## 2. Hazards

Command `c` must wait for an earlier command `e` of the same batch when they touch overlapping
bytes of the same `VkBuffer` and at least one of them writes:

- **RAW:** `c` reads what `e` writes (a true dependency).
- **WAR:** `c` writes what `e` reads (a false dependency, from reusing memory).
- **WAW:** both write it (a false dependency, from reusing memory).

Two reads never conflict.

## 3. Placement: dependency levels

```
level(c) = 1 + max { level(e) : e earlier in the batch, c conflicts with e }   (0 if none)
```

- **Recording:** commands wait in the open batch. When the batch is submitted, they are recorded
  level by level, in program order within a level. One pipeline barrier goes between
  consecutive levels.
- **Optimal barrier count:** the batch gets `levels − 1` barriers, which is the longest
  dependency chain minus one. No barrier placement for that batch can do better, since every
  link of a chain needs a barrier.
- **Reordering:** commands are recorded by level, not in program order. A command whose inputs
  are ready moves ahead of dependent work that was issued before it, as in Tomasulo's issue
  stage. For example, `A, A', B, B'` becomes `{A, B} | {A', B'}`, one barrier instead of three.
- **The barrier:** each one is a full memory barrier, (compute | transfer) → (compute | transfer),
  making shader and transfer writes available and visible to shader and transfer reads and
  writes. Chains across several levels therefore hold whatever kinds of work sit in between.
- **Batch start:** the first level of a batch gets one extra barrier when the stream recorded
  anything before, because an earlier batch may still be running. That's one barrier per batch.
- **Conservative path:** `MENSURFLOW_VULKAN_SCHEDULE=serial` gives every command its own level,
  i.e. the older barrier-before-every-command behaviour. Use it to rule the scheduler out when
  debugging, and as the baseline for timing.

## 4. Renaming: removing false dependencies

WAR and WAW hazards come from memory reuse. The tensor pool used to hand a freed buffer straight
to the next allocation of the same size. In a loop such as

```cpp
for (head...) { Tensor h = matmul(x, W[i]); y[i] = matmul(h, V[i]); }   // h freed each iteration
```

every head's `h` then got the same buffer, and the four heads were serialized by WAR/WAW hazards.
The pool now **renames**, as Tomasulo renames registers:

- A cached allocation whose last use is in the batch being recorded is handed out only as a last
  resort. Another cached allocation is taken first, otherwise a new one.
- Renaming is bounded like a physical register file. It applies only to buckets up to
  `MemoryPool::rename_limit` (64 MiB), and only while the bucket holds fewer than
  `MemoryPool::rename_buffers` (8) allocations. Past that, the buffer is reused and the
  scheduler orders the work (correct, just serialized).
- When the device is out of memory, the pool falls back to reuse.

A pure chain, `x = x W` repeated 600 times, still recycles a handful of buffers: renaming cannot
help a true RAW dependency, and the cap stops it from trying.

## 5. Lifetimes and completion

- **Buffer lifetime:** every buffer records `last_use`, the timeline value of the last batch that
  used it. Memory goes back to the driver only once the timeline has passed it. Staging memory
  is reused only once the timeline has passed it. Host writes into mapped memory wait for
  `last_use`; if that is the open batch, it is submitted first.
- **Completion:** every batch signals a timeline semaphore with its own number. A `Completion`
  holds that number; `ready()` never blocks and `wait()` does.
- **Stream order:** batches run in submission order on one queue. Barriers order commands within
  a batch, and the batch-start barrier orders a batch after the batches before it.
- **Host visibility:** the end of every batch has a GPU → host barrier, so after a timeline wait
  the host reads mapped memory directly.

## 6. What to measure (the acceptance example)

The fork/join example of `tests/ops/vulkan_test.cpp`: `A = X + Y`, `B = U − ½V`, `C = A·B` and
an independent `D`.

| Schedule | Levels | Barriers in the batch |
|---|---|---|
| serial | 4 | 4 |
| dependency levels (unified memory) | 2: `{A, B, D}`, then `C` | 2 (1 at the batch start) |
| dependency levels (staging) | 3: uploads, `{A, B, D}`, `C` | 3 |

The test asserts the level count and prints `levels`, `barriers` and `barriers_saved` for every
shape.

**Fewer barriers is not the same as GPU overlap**, and overlap needs timing evidence:

- The Programs page shows **GPU overlap**: per batch, the sum of the commands' GPU timestamp
  durations divided by the batch's span on the GPU. 1.0× means the commands ran one at a time;
  above 1.0×, commands of one level ran together.
- On an M3 Pro through MoltenVK the overlap stays below 1.0× with either schedule. MoltenVK
  records a command buffer into Metal compute encoders, which run their dispatches one after
  another, so there is no concurrency to gain there.
- **Benchmark:** `benchmarks/scheduling_benchmark.cpp` runs five dependency shapes (chain, wide,
  heads, attention, tree) with both schedules in one process (`set_gpu_schedule`).
  [Results on the M3 Pro](../benchmarks/bakir-m3pro-scheduling-2026-12-20.md):
  - **n = 64–128:** the GPU time per batch drops by 1.2–1.65×. Each barrier removed saves about
    15–20 µs, even without overlap, because a barrier drains the GPU.
  - **n = 256–512:** about 1.00×.
  - **The `chain` control:** 1.00× throughout.
- Native drivers, measured 2026-12-27 (GPU time, serial / levels, `wide` at n = 64):
  - **AMD, [RX 5700](../benchmarks/vgastan-rx5700-relu-scheduling-2026-12-27.md):** independent
    dispatches do run together. 7.3× on the GPU and 2.3× on the wall clock, overlap 7.0; at n = 512
    the GPU is already full and 1.2× is left.
  - **NVIDIA, [RTX 3060](../benchmarks/asja-rtx3060-2026-12-27.md):** no overlap above 1.0 and
    1.14× on the GPU. The wall clock still gains, up to 2.27×.

## 7. Not done yet

- **Byte ranges for dispatches.** A kernel could declare the subrange it touches (offset and
  extent from its push constants). Views of one allocation would then stop conflicting.
- **More than one queue.** Independent levels could go to a second queue, ordered with
  semaphores. The single-queue levels have to show overlap first.
- **CUDA.** Streams and events would play the role of levels and barriers. CUDA already runs
  independent kernels of different streams concurrently, so there the work is putting each
  level's kernels on separate streams.
- **Metal.** `MTLDispatchTypeConcurrent` encoders with `memoryBarrier(scope:)` between levels,
  the same scheme.
