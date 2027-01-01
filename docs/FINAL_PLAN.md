# Final plan

What the finished library looks like, and the order we get there in. Written 2026-12-31.

> **On the `rewrite` branch:** "Where we are today" and "Already in place" describe the original code on
> `main`. Here, they are the list of things to bring back, rewritten to [`CODE_STYLE.md`](CODE_STYLE.md)
> and designed by [`LIBRARY_DESIGN.md`](LIBRARY_DESIGN.md). Docs mentioned by name (`SCHEDULING.md`,
> `MEMORY_REUSE.md`, ...) and paths like `src/core/autograd.cpp` are on `main`, under `docs/plan/` and `src/`.

The library has five layers, and each one has to be finished before it is worth polishing the next:

1. **Kernels**, written to use the GPU fully.
2. **Infrastructure** around the kernels: streams, barriers, data movement, allocation.
3. **Auto-tuning**: kernel parameters and device choice, per call, read from a tuning file.
4. **User experience**: programs that read like PyTorch.
5. **Benchmarks** against PyTorch, per kernel and per program, on the same hardware and vendor.

## Scope: BLAS first

Until the five layers work end to end, we only work on the BLAS group from the observability tool:

| Level | Kernels |
|---|---|
| 1 (vector) | `dot`, `scal`, `asum`, `nrm2`, `copy` |
| 2 (matrix–vector) | `matvec`, `gemv`, `ger` |
| 3 (matrix–matrix) | `matmul`, `gemm`, `gemm_strided_batched` |

No new kernels outside this list until these 11 are finished on every backend. "Finished" is defined at the
end of this document.

### Where we are today

| Kernel | CPU | Metal | CUDA | Vulkan |
|---|---|---|---|---|
| `dot` | ✅ own | ✅ own | cuBLAS | ✅ own |
| `scal`, `asum`, `nrm2`, `copy` | ✅ own | ❌ | cuBLAS | ✅ own |
| `matvec`, `gemv`, `ger` | ✅ own | ❌ | cuBLAS | ✅ own |
| `matmul`, `gemm` | ✅ own (tunable) | ✅ own (tunable) | cuBLAS | ✅ own (tunable) |
| `gemm_strided_batched` | ✅ own | ❌ | cuBLAS | ✅ own |

- **CUDA** calls cuBLAS for all 11, which is what the rewrite keeps (see
  [What we write and what we wrap](#what-we-write-and-what-we-wrap)).
- **Metal** is missing 8 of the 11. On `main` it uses its own kernels and MPSGraph; the rewrite uses MPS
  instead, plus our kernels for the gaps.

### Which backend runs a kernel

- **Order of preference:** CUDA > Metal > Vulkan > CPU. `default_device()` already uses this order.
- **NVIDIA:** an NVIDIA machine never picks Vulkan over CUDA.
- **Mac:** a Mac always picks Metal.
- **Vulkan is the fallback,** for AMD, Intel and anything else. It has to be correct and reasonably fast.
- **CPU vs GPU:** whether a given call is better off on the CPU is not decided by this order. That is a
  tuning decision (layer 3).

### What we write and what we wrap

*Decided 2026-12-31.* Where the vendor has a kernel library, we call it; where it doesn't, we write the
kernel. Everything above the kernels is always ours.

| | CUDA | Mac (Metal device) | CPU | Vulkan |
|---|---|---|---|---|
| Vendor kernels we call | cuBLAS | MPS (Metal Performance Shaders) | none | none |
| Kernels we write | the gaps, and every fused kernel | the gaps, and every fused kernel | all of them | all of them |
| Streams / command buffers, barriers, memory, data movement | ours | ours | ours | ours |
| The graph and fusion (the second part of the project) | ours | ours | ours | ours |

- **Why MPS and not MPSGraph:** MPSGraph is a graph compiler. It builds the graph, fuses operations and plans
  memory by itself, which is exactly what our graph layer is going to do. Under our layer it would either
  get one op at a time (nothing to fuse) or take the fusion decisions away from us. MPS is imperative, one
  kernel per call, like cuBLAS: we keep the command buffers, the order and the memory. `MPSMatrix` also
  takes an offset and a row stride, so views need no copy.
- **Where the 11 kernels come from on the vendor backends:**

  | Kernel | CUDA | Mac |
  |---|---|---|
  | `matmul`, `gemm`, `gemm_strided_batched` | cuBLAS | MPS: `MPSMatrixMultiplication` (alpha, beta, transposes, batches at a stride) |
  | `matvec`, `gemv` | cuBLAS | MPS: `MPSMatrixVectorMultiplication` |
  | `dot`, `scal`, `asum`, `nrm2`, `ger` | cuBLAS | **ours** (small Metal compute kernels) |
  | `copy` | cuBLAS | a blit (`MTLBlitCommandEncoder`) |

- **Fused kernels are always ours, on every backend.** `relu(gemm(x, w) + b)` as one pass can't be built
  from single cuBLAS or MPS calls. Once the graph layer decides to fuse a chain, it runs our kernel; an
  unfused op, e.g. a big `gemm` on its own, keeps calling the vendor library, which is hard to beat there.
  cuBLASLt's epilogues (bias and ReLU fused into a `gemm`) are the one vendor exception worth checking.
- **What that means for the layers below:**
  - **Layer 1 (kernels):** the optimization work goes into the Vulkan kernels, the CPU's memory-bound kernels
    (`dot`), the Metal gap kernels, and later the fused kernels. Vendor kernels are used as they are.
  - **Layer 3 (tuning):** our kernels have tile and block parameters. A vendor kernel has none, so for it
    tuning chooses the device, and the implementation where there are two (e.g. `cublas` or `own`).
    A `GemmTiles` value on a vendor call is an error that says the vendor library chooses its own tiles.
  - **Layer 5 (benchmarks):** on CUDA and the Mac, PyTorch calls the same vendor kernels for single ops
    (on the Mac, mostly through MPSGraph). The comparison there measures our overhead per call and,
    later, what our graph layer gains by fusing and by avoiding waits; on the CPU it also measures the
    kernels themselves.

## 1. Kernels written to use the GPU fully

These rules are for the kernels we write: CPU, Vulkan, the Metal gap kernels, and fused kernels on any
backend.

The terms below are CUDA's. The same ideas exist on every vendor:

| CUDA | Metal | Vulkan / GLSL |
|---|---|---|
| block | threadgroup | workgroup |
| warp (32) | SIMD-group (32) | subgroup (32 or 64 on AMD) |
| shared memory | `threadgroup` memory | `shared` |
| `__shfl_down_sync` | `simd_shuffle_down` | `subgroupShuffleDown` (`GL_KHR_shader_subgroup`) |
| registers | registers | registers |

### The rules every kernel follows

- **Memory hierarchy:** every value is read from global memory as few times as possible. Data that is
  reused lives in shared memory, and data reused by one thread lives in registers.
  - **Level 1:** each element is read exactly once.
  - **Level 2:** each element of the matrix is read once.
  - **Level 3:** a tile of A and B is loaded into shared memory once and used by the whole block; each
    thread keeps a small `tm × tn` tile of C in registers.
- **Coalesced access:** the 32 threads of a warp read 32 consecutive elements, so one memory transaction
  serves the whole warp. Where alignment allows, threads use vector loads (`float4`).
- **No shared-memory bank conflicts:** pad shared-memory tiles (e.g. `[TILE][TILE + 1]`) when threads read
  them column-wise.
- **Reductions use warp shuffles:** values are combined in registers inside the warp, and shared memory is
  only used between warps. A reduction ends with one atomic per block, or a second small pass, instead of
  one atomic per thread.
- **Enough work in flight:**
  - **Occupancy:** enough resident warps per SM to hide memory latency. We check it with the occupancy
    calculator on CUDA, and with `maxTotalThreadsPerThreadgroup` and register use on Metal.
  - **No tail effect:** the grid has many more blocks than the GPU has SMs, or uses a grid-stride loop
    sized to the GPU. A grid barely larger than the number of SMs leaves the last blocks running almost
    alone.
- **Tensor and matrix units are optional:** tensor cores (`mma` / WMMA) on NVIDIA and `simdgroup_matrix`
  on Apple belong in `gemm` once the plain tiled kernel is finished. They are a later step, not a
  requirement.

### Per kernel group

| Group | Bottleneck | Target | Technique |
|---|---|---|---|
| `copy`, `scal` | memory bandwidth | ≥ 80% of peak bandwidth | `float4` loads, grid-stride loop |
| `dot`, `asum`, `nrm2` | memory bandwidth | ≥ 70% of peak bandwidth | per-thread partial sums in registers → warp shuffle → shared → one atomic or a second pass; `nrm2` scaled to avoid overflow |
| `matvec`, `gemv` | memory bandwidth (A is read once) | ≥ 70% of peak bandwidth | row-major: one warp per row, `x` staged in shared memory, a warp-shuffle sum; transposed: a coalesced column walk |
| `ger` | memory bandwidth (A is read and written once) | ≥ 70% of peak bandwidth | `x` and `y` slices in registers or shared memory, A updated in coalesced tiles |
| `matmul`, `gemm`, `gemm_strided_batched` | compute (large n), bandwidth (small n) | ≥ 60% of peak FLOPs at n ≥ 1024 | shared-memory tiles `bm × bn × bk`, a `tm × tn` register tile per thread, double-buffered tile loads; batched = `blockIdx.z` over the batch |

"Peak" means the measured peak of the machine, from a bandwidth or FMA micro-benchmark on each person's GPU,
not the number on the datasheet. Every kernel reports its percentage of that peak in the observability tool,
next to its time. That number tells us when a kernel is done, which raw time can't.

## 2. Infrastructure around the kernels

### Already in place

| Part | What it does | Doc |
|---|---|---|
| Dependency levels (Tomasulo) | one barrier between levels instead of one per command; up to 7.3× on the RX 5700 | `SCHEDULING.md` |
| Buffer renaming | new buffers for independent work, so reuse doesn't create false dependencies | `SCHEDULING.md` |
| Memory pools on every backend | freed buffers are reused by size class; the minimum buffer count is proved by the liveness planner | `MEMORY_REUSE.md` |
| Explicit transfers | `.to(device)` moves data; same device = no copy; a device mismatch throws (becomes the strict mode in 2.1) | `SCHEDULING.md` |
| Readback through a cached copy | fixes 1.7 s → ms reads on integrated GPUs | commit `ead6f89` |
| Memory types | device-local for tensors, host-visible staging, cached readback | `VULKAN_DESIGN.md` |

### Still to do

**2.1 When data moves: only when the program says so, and never more than needed.** Decided on
2026-12-31, replacing automatic movement: an op never moves its inputs. Moving data to a device is always
an explicit `to()` in the program, so every upload is visible in the code. Reading values on the host
(`to_vector`, `item`, printing) still downloads by itself, once. The table of moving functions is in
`include/mensurflow/tensor.hpp`, and the `data_movement` client shows it, next to the same program in
PyTorch, which has the same rule.

**The model:** a tensor can have a valid copy on more than one device at once. Each tensor's storage keeps,
per device, a copy and a flag that says whether that copy is up to date (a *version* number):

| Event | What happens |
|---|---|
| A kernel on device D **reads** a tensor | D must have a copy: it's used and nothing moves. Otherwise the call is an error that names the `to()` that moves the tensor. |
| A kernel on D **writes** a tensor (its result) | Only D's copy is valid. Copies on other devices become stale. |
| The host **reads** a tensor (print, `item()`, `to_vector()`, comparisons) | If the host copy is valid, it's used. Otherwise it's read back **once**, and the GPU copy **stays valid**, so nothing is uploaded again. |
| The host **writes** a tensor (`data()` for writing, `fill`) | Only the host copy is valid. The GPU copy is uploaded again on the next kernel that needs it. |

**Example:** the loop you described.

```cpp
auto a = mf::to(mf::randn({1024, 1024}), gpu);  // the two uploads, in the program
auto b = mf::to(mf::randn({1024, 1024}), gpu);
for (int i = 0; i < 100; ++i) {
    a = a + b;                         // runs on the GPU
    std::cout << a << "\n";            // reads a on the host
}
```

| | Moves to the GPU | Moves to the host |
|---|---|---|
| Before the loop | `a` and `b`, once each, by the two `to()` calls | |
| Iteration 1 | none | the new `a` |
| Iterations 2–100 | **none**: `b` is still valid on the GPU, and `a` is the previous result, which never left | the new `a`, because its value changed |
| Total | 2 | 100, the minimum, since every printed value is new |

Printing the same `a` twice in a row costs one readback, not two.

**Where a kernel runs:** the device the call names, else the device of its first input. Inputs on
different devices are an error naming the `to()` that fixes it; the library never picks one to move.

**What stays the same:**
- **Kernel results stay on the device they were computed on.** A result used by the next kernel never
  goes to the CPU and back.
- **`x.to(dev)` is the only move to a device,** which also makes it the way to upload early (prefetch).
- **Every move is visible:** in the code (a `to()` or a host read), and in the transfer counters
  (`device_stats()`), shown in the observability tool.

**Implementation notes:**
- **Metal on Apple:** CPU and GPU share memory, so every copy is valid everywhere at once and nothing ever
  moves. The flags matter only for synchronization (wait for the GPU before the host reads).
- **Writes through views:** a write through a view makes the whole storage stale on other devices. Tracking
  validity per byte range is possible later but not needed now.
- **Freeing:** a stale copy is given back to the pool immediately, so a tensor that moved to the host doesn't
  hold GPU memory it can never use again. A valid copy is kept until the tensor dies or memory runs out; then
  copies that are also valid somewhere else are dropped first.

**2.2 Overlapping copies and kernels (pipelining).** While a kernel runs, the next batch's data is already
being copied, so the SMs and the PCIe link are never idle at the same time:
- **CUDA:**
  - several streams, plus events for dependencies between streams;
  - pinned (page-locked) host memory, so copies can be asynchronous;
  - `cudaMemcpyAsync` on a copy stream while kernels run on a compute stream.
- **Vulkan:** a dedicated transfer queue (when the GPU has one), with timeline semaphores between the
  transfer and compute queues.
- **Metal:** unified memory, so there is nothing to copy. On Apple, pipelining means submitting the next
  command buffer before the previous one finishes, which we do in part.
- **API:** two ways to use it:
  - `x.to(cuda, non_blocking=true)` as in PyTorch;
  - a small `Prefetcher` that double-buffers inputs for loops over batches.

  The dependency levels need to know which stream a buffer was last used on, so every buffer records its
  last stream and event.
- **Measurement:** the Programs timeline already shows the GPU row. It gets a separate row for copies, so
  overlap can be seen.

**2.3 Other infrastructure ideas,** in order of expected value:
1. **Exact byte ranges in hazard tracking.** Today a dispatch declares its whole buffer. With exact ranges,
   kernels writing disjoint halves of one buffer can share a level. This is a prerequisite for any arena or
   sub-allocator.
2. **Reductions without a sync.** `dot`, `asum` and `nrm2` keep their result on the device as a 0-d tensor,
   so a chain of them doesn't stop the GPU after every call. It is read back only when the host asks
   (see 2.1).
3. **Reusing recorded work.** A program that repeats the same sequence of kernels records it once and
   replays it: CUDA Graphs on NVIDIA, pre-recorded command buffers on Vulkan, indirect command buffers on
   Metal. This removes the per-call launch cost, which is what dominates small kernels.
4. **Fused epilogues.** `gemm` + bias + activation in one kernel instead of three, so C is written to
   global memory once instead of three times.
5. **Pipeline and descriptor caching:** compile each shader or kernel variant once per device, and keep the
   cache on disk between runs.

## 3. Auto-tuning

### Two kinds of parameters

Every kernel call has:
- **User parameters:** what the user's data looks like, i.e. shapes, strides, `dtype`, transpose flags, and
  the input device. These are fixed by the program and mostly the same from one iteration to the next.
- **Kernel parameters:** how the kernel does its work, e.g. tile sizes (`bm`, `bn`, `bk`, `tm`, `tn`),
  threads per block, vector width, unrolling, and the **device**. The user never has to know about these.

Tuning means: **for a fixed set of user parameters, find the kernel parameters with the lowest time.** The
user parameters define the function; the kernel parameters are its inputs. The function is unknown,
discrete, noisy and has no gradient.

The kernel page in the observability tool already shows this split: user parameters in blue, kernel
parameters in green.

### Discrete, predefined values

Every kernel parameter has a fixed list of allowed values, declared next to the kernel. Nothing outside the
list is ever tried.
- **Rule for sizes:** powers of two up to 64, then steps of 32: `2, 4, 8, 16, 32, 64, 96, 128, 160, …`. The
  upper bound depends on the parameter: 1024 for threads per block, the shared-memory limit for tiles.
- **Invalid combinations are skipped and recorded as invalid,** not measured. Examples: a tile that
  doesn't fit in shared memory, or more threads than the device allows.

### The tuning file

> Built 2026-12-31: `include/mensurflow/tuning.hpp` and `src/tuning/` (the space, `optimize()` with
> systematic, random, genetic and annealing search, a fixed number of runs per point, the file), wired into `dot`, `gemm` and `matmul`; `client/autotune.cpp`
> shows it. A search blocks the call that starts it (the online variant below is not built).
>
> Extended 2026-12-31 to every other op: its `Kernel` has `threads` and `simd` (CPU) and `block` and `items`
> (our map and reduce kernels on Metal, Vulkan and CUDA). Each op is tuned under its own name, keyed by its
> input shapes (`a0=4096 a1=4096`, `b0=...`) and the options that change its work (an axis, a kernel size).
> An op built from other ops is tuned as a whole, and the ops inside it run with its parameters
> (`src/ops/tuned.hpp`). Ops taking a `GemmKernel` (conv, einsum, level-2 BLAS) are tuned through their gemm.
> `best_device_for(op, shapes)` returns the device an auto search recorded.

- **Where it is:** the program's choice (decided 2026-12-31). The library has no tuning file until the
  program declares one: `configure_tuning({.file = "..."})`, `--tuning-file PATH` or `MENSURFLOW_TUNING_FILE`.
  Without one, calls use the defaults, and `autotune` is an error that says how to declare it.
- **Reading:** every kernel call always reads the tuning file, looking up its entry by
  `kernel + device + user parameters`.
  - **Entry found:** its kernel parameters are used.
  - **Close entry:** the same op, device and flags, every size within 2×: its parameters are used.
  - **No entry:** the kernel's defaults are used.
- **Writing:** only when the user asked for tuning for that call, or for the whole program:
  - **for one call:** `matmul(a, b, {.autotune = true})`;
  - **for the whole program:** `--autotune`, `configure_tuning({.autotune = true})` or `MENSURFLOW_AUTOTUNE=1`.
  - **On a chosen device** only that device is searched; **on auto** every device is, and the file also
    records the fastest device, which `<op>_device()` (`matmul_device(m, n, k)`) returns so the program can
    move its data there.

  A call with tuning on and no entry tunes **while the program runs**: each real call measures one
  candidate. When the search ends, the best point is written to the file. The next run, with or without the
  flag, reads it and is fast from the first call.
- **Contents:** each entry stores the machine (CPU and GPU name, driver) and the default's time next to the
  best time. A file copied to another machine is ignored, not trusted.
- **Choosing parameters by hand:** a user who knows better can set kernel parameters directly, e.g.
  `matmul(a, b, {.tiles = {.bm = 128, .bn = 64}})`. That takes priority over the file.
- **One struct per op:** every op has its own `<Op>Kernel` with the device, `autotune`, and only the
  parameters its kernel has (`DotKernel` has `threads` and `items`; `GemmKernel` has the tiles). Typed fields
  rather than a map of names, so a misspelled or foreign parameter is a compile error. The controller checks
  each set value against the op's list and rejects parameters on a vendor kernel (cuBLAS, MPS), which has
  none of ours.

### The device is a tuning parameter too

> Changed by 2.1 (2026-12-31): an op no longer moves its inputs, so the tuner can't send a call to another
> device by itself. What follows becomes advice: the tuner measures where a call would be fastest,
> transfers included, and reports it (e.g. "this gemm is 3× faster on the CPU"); the program moves its data.

For small inputs, moving data to the GPU costs more than the kernel saves.
- **What is compared:** when tuning, the device is one more axis of the search. The candidate times include
  the transfer cost of every input that has no valid copy on that device yet (2.1).
- **The result:** a mapping like "`gemm` at 32 × 32 → CPU; at 512 × 512 → CUDA". It replaces the "most input
  bytes" rule from 2.1 for that call.
- **Valid copies change the answer:** an input already valid on the GPU costs nothing to use there, but
  would cost a readback on the CPU. The tuner keys its choice by where the inputs are valid, not just by
  their shapes. "Small `gemm`, inputs on the host" can go to the CPU while "small `gemm`, inputs already on
  the GPU" stays there.
- **Auto is a device value:** `Device{}` (or `mf::auto_device()`, `--device auto`) means "the tuner's choice".
  A call resolves its device in this order, each auto level handing on to the next:
  1. the call's own `.device`;
  2. the program's default device (`--device` or `set_default_device()`), auto unless set;
  3. the tuning file's device for this op and these user parameters, including where the inputs are valid;
  4. without an entry: the device holding the inputs, else `best_device()`.
- **A user's explicit choice wins:** a device set at level 1 or 2, or with `.to()`, is never overridden by
  tuning.
- **Fixed kernel parameters narrow auto:** `gemm(a, b, nullptr, {}, {.tiles = {.bm = 64}})` with an auto
  device only considers devices whose gemm kernel is ours (CPU, Vulkan), because only those have tiles. On a
  vendor device chosen by the user, the same call is an error.

### Search methods

The space is a discrete grid. We implement every method behind one interface, so they can be compared on
the same kernels:

| Method | Idea | When it fits |
|---|---|---|
| **Exhaustive (systematic)** | every valid point | reference; small spaces; the slowest |
| **Coordinate binary sampling** | one axis at a time, coarse to fine (exists today) | the current default |
| **Random search** | N random valid points | surprisingly strong baseline; easy to stop at any budget |
| **Random local search (hill climbing)** | start somewhere, move to a better neighbour, restart when stuck | smooth spaces |
| **Simulated annealing** | like hill climbing, but sometimes accepts a worse neighbour, less often over time | spaces with local minima |
| **Genetic algorithm** | population of points, crossover of good ones, mutation | many interacting parameters |
| **Particle swarm (discrete)** | points move towards their own and the swarm's best, snapped to the grid | many parameters, cheap evaluations |
| **Successive halving** | measure many points briefly, keep the best half, measure longer | noisy timings |
| **Bayesian optimization** | a model of the time function picks the most promising point next | expensive evaluations (large kernels) |

Every method shares:
- **A budget:** the maximum number of points or seconds.
- **Noise handling:** each point gets a median of several runs; at the end, the winner is timed again next
  to the default, and only that comparison is reported. (A grid tune once showed 1.39× that turned out to
  be 1.07×.)
- **Invalid points cost nothing.**
- **The same output:** the best point, the default's time, and every measured point, so the observability
  heatmap can show it.

How we choose the default method: run all of them on the 11 BLAS kernels with the same budget, and compare
how close each one gets to the exhaustive optimum. That's a report, not a guess.

## 4. User experience

A program using the library should read like the same program in PyTorch. When in doubt, do what PyTorch
does, with the same names, the same defaults and the same errors:

```cpp
#include <mensurflow/mensurflow.hpp>
namespace mf = mensurflow;

int main(int argc, char** argv) {
    mf::init(argc, argv);                       // reads --mf-autotune and friends; leaves other args alone

    auto a = mf::randn({1024, 512});            // on the host; no device to think about
    auto b = mf::randn({512, 256});

    auto c = mf::matmul(a, b);                  // a and b go to the best GPU once; tuned if an entry exists
    auto s = mf::sum(c);                        // c never leaves the GPU

    std::cout << s.item() << "\n";              // s comes back; c, a and b stay valid on the GPU
}
```

Goals:
- **No wrappers around user code to make tuning work:** no lambdas and no `Algorithm` classes. A flag is
  enough.
- **PyTorch's names:**
  - `randn`, `zeros`, `ones`, `arange`;
  - `.to()`, `.cpu()`, `.item()`, `.shape()`;
  - `matmul`, and `operator+`, `operator*` and so on, where C++ allows them.
- **Device bookkeeping like PyTorch's:** data goes to a device with `.to(dev)`, and mixing devices in one
  op is an error (2.1). Reads on the host copy back by themselves.
- **Errors that say what to do,** in strict mode: for example, "inputs are on cuda:0 and cpu: move one with
  .to()".
- **Printing a tensor works** on any device.

## 5. Benchmarks against PyTorch

### Per kernel

For every kernel that has a PyTorch counterpart:
- **Same work:** the same shapes, `dtype` and values as input, and the same output. Both outputs are checked
  against each other, with the maximum difference reported, before any time counts.
- **Same hardware and vendor:**

  | Machine | Ours | PyTorch |
  |---|---|---|
  | Mac | Metal | `mps` |
  | NVIDIA | CUDA | `cuda` |
  | Any | CPU | `cpu` |

  Vulkan has no PyTorch counterpart. It is compared only against our own other backends on the same
  machine, never against PyTorch on a different API.
- **Metrics:**
  - **Kernel time:** our trace span or GPU timestamps against PyTorch's `torch.profiler` device time.
  - **Wall time per call,** synchronized on both sides.
  - **Peak device memory:**
    - ours: `memory_stats(dev).peak_bytes`;
    - PyTorch: `torch.cuda.max_memory_allocated()`, or `torch.mps.driver_allocated_memory()` on a Mac.
- **Sizes:** the observability tool's small, medium and large sizes, plus the network shapes Asja already
  benchmarks.

`observability/bench/torch_bench.py` and `torch_ops.py` already do most of this. They need the output check,
the memory metric and the vendor pairing enforced.

### Per program

A small program written twice, once with our library (`observability/programs/<name>.cpp`) and once in
PyTorch (`observability/programs/torch/<name>.py`):
- **Same algorithm:** the same sequence of kernels on the same data, built only from the 11 BLAS kernels at
  first. For example: an MLP forward pass as a chain of `gemm`s, a batched attention head with
  `gemm_strided_batched`, and power iteration with `gemv` + `nrm2` + `scal`.
- **Same vendor:** the same rule as for kernels.
- **What is timed:** only the program body, after setup, synchronized at the end, as the median over N
  iterations.
- **Metrics:** time, peak memory, and the number of host↔device transfers. That last one is where explicit
  movement and the scheduler should show up.

## Order of work

1. **Measure the peaks.** A bandwidth and FMA micro-benchmark per machine, and a "% of peak" column in the
   observability tool. Without this, "optimal" has no number.
2. **The kernels (layer 1),** following [What we write and what we wrap](#what-we-write-and-what-we-wrap):
   - CPU: all 11, the naive reference first, then the fast versions;
   - Mac: MPS for levels 2–3, our Metal kernels for `dot`, `scal`, `asum`, `nrm2`, `ger`, a blit for `copy`;
   - CUDA: cuBLAS for all 11;
   - Vulkan: all 11, correct and reasonably fast.
3. **Data movement (2.1):** per-device copies in `Storage`, uploads only through `to()`, readback only for
   missing host copies, and 0-d results on the device for reductions (2.3.2). Done when
   the `a = a + b; print(a)` loop over 100 iterations shows 2 uploads in total and 1 readback per iteration
   in the transfer counters.
4. **Tuning (layer 3):**
   - a per-call `autotune` option;
   - the discrete value lists for every BLAS kernel;
   - the device as a tuning axis;
   - the search-method interface, plus random search and random local search;
   - the other methods afterwards, with the comparison report.
5. **Benchmarks (layer 5):** the output check, the memory metric and the vendor pairing in `torch_bench.py`;
   three program twins.
6. **Pipelining (2.2):** CUDA streams, pinned memory and the non-blocking `.to`; then the Vulkan transfer
   queue.
7. **User experience (layer 4):** `mf::init`, `best_device`, `item`, printing, and PyTorch names. Some of
   this can happen in parallel with any step above.
8. **Infrastructure ideas 2.3.1, 2.3.3, 2.3.4,** measured one at a time.
9. **Only then:** new kernels outside the BLAS group.
10. **Done on 2027-01-01:** autograd on every device, in [`AUTOGRAD.md`](AUTOGRAD.md). What follows is the plan as
    written. **Low priority, only if there is time: autograd on the GPU.** Autograd exists today for CPU f32 only
    (`src/core/autograd.cpp` throws for other devices), which is why the `mlp` demo fails on the GPU.
    Nothing in steps 1–9 needs it.
    - **Why it's cheap once the BLAS layer is done:** the backward of a BLAS kernel is BLAS.
      - `matmul`: `∂A = g·Bᵀ` and `∂B = Aᵀ·g`, two `gemm`s with transpose flags;
      - `gemv`: `∂A` is a `ger`, and `∂x` is a transposed `gemv`;
      - `scal` and `dot`: a `scal`.
    - **The work:**
      - lift the CPU-only check;
      - keep gradients on the tensor's own device;
      - make `mlp` run on CUDA and Metal;
      - add a training-step benchmark against PyTorch on the same vendor.
    - **Alternative:** users can build it themselves as a client, in about 150 lines on top of our kernels
      (`Var` nodes with a backward closure, a topological sort, gradient accumulation). The library then
      only has to provide fast kernels, transpose flags, `*_backward` helpers and `sum_to_shape`.

## When a kernel is finished

A BLAS kernel is finished when, on the CPU, CUDA, the Mac and Vulkan:
- it matches a double-precision CPU reference within tolerance, including strided and transposed inputs;
- **if it is our kernel:** it reaches its target percentage of the machine's peak (table in layer 1), or a
  written explanation says why it can't, and its kernel parameters have value lists with a tuning entry for
  the standard sizes;
- **if it is a vendor kernel:** our per-call overhead on top of the vendor call is measured, and the device
  choice is tuned for the standard sizes;
- it has a benchmark row against PyTorch on the same vendor, with time and memory;
- the observability tool shows all of the above.

## Open decisions

- **CUDA: our kernels, or cuBLAS?** *Decided 2026-12-31:* cuBLAS, and MPS on the Mac; our own kernels only
  where the vendor library has none, and for fused kernels. See
  [What we write and what we wrap](#what-we-write-and-what-we-wrap).
- **The CPU's gemm: ours, or the system BLAS?** *Decided 2026-12-31:* the system BLAS (Accelerate, OpenBLAS)
  by default, by the same rule: ours was 8–12× slower than Accelerate, which uses the M3's matrix unit
  ([`BENCHMARKS.md`](BENCHMARKS.md)). Our OpenMP kernel runs when a call sets `threads` or `simd`, and where the
  build has no BLAS. `dot` keeps ours: it is memory-bound, and Accelerate's single-threaded `sdot` was slower.
- **Explicit movement (decided 2026-12-31):** every program carries its `.to()` calls, as in PyTorch, and in
  exchange no op moves data behind the program's back. Automatic movement was the earlier default.
- **What a tuning entry is keyed by:** exact user parameters, or size buckets (e.g. n rounded to powers of
  two)? Exact is simpler and never wrong, but an ML program with variable batch sizes would fill the file.
  This plan starts exact; buckets can come later.
