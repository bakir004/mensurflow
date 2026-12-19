# The Vulkan backend

![The Vulkan backend](vulkan_architecture.png)

([SVG](vulkan_architecture.svg). The design notes this implementation started from are in
[plan/VULKAN_DESIGN.md](plan/VULKAN_DESIGN.md).)

## Why Vulkan needs layers

CUDA lets you write `kernel<<<grid, block>>>(a, b, c)`. To do the same in Vulkan you need, in order:
an instance, a physical device, a logical device and a queue, a buffer and its memory (with a
memory type picked by hand), a shader module, a descriptor-set layout, a pipeline layout, a
pipeline, a descriptor pool and set, a command pool and a command buffer, a barrier, a submit, and
a fence or semaphore to wait on. Then each object has to be destroyed in the right order. A naive
backend repeats all of that in every op.

Kernel libraries that target Vulkan (ggml's Vulkan backend, PyTorch's Vulkan backend, Kompute,
IREE) answer this with the same handful of ideas. We use them too:

| Idea | Where | What it buys the kernel author |
|---|---|---|
| RAII handles | `core/handle.hpp` | No destroy calls, no leaks, correct destruction order for free |
| A device object that owns everything | `core/device.hpp` | One place for limits, queue, memory, pipelines |
| Memory pool with deferred release | `core/memory.hpp` | Tensors allocate and free as on the CPU, cheaply |
| Pipelines created lazily from a key | `core/pipeline.hpp` | Never build a pipeline; tile sizes become specialization constants |
| A stream that batches work | `core/stream.hpp` | Never touch a command buffer, barrier, submit or fence |
| One `launch()` call | `kernel.hpp` | A kernel is "fill Params, pick a grid, launch" |

## Reading the diagram from top to bottom

**Library.** Nothing above the backend changed. `matmul()` validates its arguments and calls
`dispatch()`. That finds the backend owning `vulkan:0` and the kernel registered for
`(Matmul, Vulkan, F32)`, and calls it with an `OpArgs` and the device's `Stream`. `VulkanBackend`
(`backend.cpp`) is the adapter between that interface and the classes below.

**Your kernel.** This is the only part a new op needs. It has two halves that talk through three
channels, colour-coded in the picture:

- **Bindings.** `{in(a), in(b), out(c)}` in C++ become `binding = 0, 1, 2` of set 0 in GLSL. Each
  binds the tensor's whole `VkBuffer`. The shader adds the tensor's offset, which is why views
  that start partway into their storage need no copy.
- **Push constants.** The C++ `Params` struct is copied into the shader's `push_constant` block
  (sizes, offsets, scalars). Keep the two field lists identical. At most 128 bytes, which `launch`
  checks at compile time.
- **Specialization constants.** `{threads, bm, bn, bk, tm, tn}` become `constant_id = 0..5`.
  The driver compiles them in as constants, so loops over tile sizes unroll and arrays sized by them
  live in registers or shared memory. Each distinct set of values is a separate pipeline, compiled
  the first time it is launched. That is what makes the auto-tuner's tile search possible.

**Kernel API (`kernel.hpp`).** These are the helpers a kernel calls: `in/out/inout`, `offset`,
`u32` (rejects sizes that do not fit 32-bit shader indexing), `groups_1d/groups_2d`, `launch`,
`zero`, and `device_of(stream).caps()` for the device's limits.

**Core.** The plumbing is in `core/`:

- **Stream.** `launch()` gets the pipeline from the registry, allocates a descriptor set from the
  open batch's pool, writes the buffers into it, records a barrier, binds, pushes constants and
  dispatches. It does **not** submit. A batch (one command buffer) collects many commands and is
  submitted when the host needs data, or after 256 launches. The batch's number is the value a
  *timeline semaphore* reaches when the GPU finishes it, so "is this work done?" is a comparison
  of two integers. `copy_h2d`/`copy_d2h` implement `detail::Stream` for `Tensor`: plain `memcpy` on
  unified memory (Apple silicon, integrated GPUs), staging buffers plus recorded copies on discrete
  GPUs.
- **PipelineRegistry.** Maps (shader, number of bindings, push-constant size, specialization
  values) to a `DescriptorSetLayout + PipelineLayout + Pipeline`. All three follow from that key, so
  kernels never describe them.
- **MemoryPool and VulkanBuffer.** Covered in the section on memory below.
- **Device and Instance.** Instance loads Vulkan, enables MoltenVK's portability mode and,
  optionally, the validation layer, and ranks GPUs. Device creates the logical device and the
  compute queue, records `DeviceCaps`, and owns the pool, the registry and the stream.
- **vulkan.hpp, loader.cpp and handle.hpp.** These are the foundation. The loader `dlopen`s
  `libvulkan` at run time (like volk), so a machine without a Vulkan driver runs the library
  without the backend instead of failing to start. `check()` turns every `VkResult` into a
  `VulkanError` that names the call. `Owned<T, vkDestroyT>` is the one RAII template for all
  handles.

**Driver.** The Vulkan loader picks an ICD. On macOS that is MoltenVK, which translates SPIR-V to
Metal Shading Language and runs it through Metal. Elsewhere it is the vendor driver, or Mesa
(including lavapipe, which runs Vulkan on the CPU and is useful for CI with
`MENSURFLOW_VULKAN_ALLOW_CPU=1`).

## One call over time

The bottom-left panel is the most important picture to understand. `c = matmul(a, b)` returns
after about a microsecond, because it only *recorded* a dispatch into the open batch. The GPU is
still idle. Later ops record into the same batch. When the host reads, `c.to_vector()` submits the
batch (`vkQueueSubmit`, signal 7), waits for the timeline to reach 7 (`vkWaitSemaphores`), and
copies the result out. The dashboard's *Call breakdown* shows exactly this: a ~1 µs `kernel` span,
and the GPU time inside `Tensor::copy_to_host`.

## Synchronization

The stream records two kinds of GPU work: **compute** (dispatches) and **transfer** (buffer
copies, fills, staging uploads and readbacks). Before each command it records a memory barrier from
the kind of the previous command to the kind of this one. Each barrier names exactly those pipeline
stages and access types:

| Previous → next | Source stage / access | Destination stage / access | Example |
|---|---|---|---|
| transfer → compute | `TRANSFER` / `TRANSFER_WRITE` | `COMPUTE_SHADER` / `SHADER_READ \| WRITE` | an upload, then the kernel that reads it |
| compute → compute | `COMPUTE_SHADER` / `SHADER_WRITE` | `COMPUTE_SHADER` / `SHADER_READ \| WRITE` | a kernel, then a kernel that reads its output |
| compute → transfer | `COMPUTE_SHADER` / `SHADER_WRITE` | `TRANSFER` / `TRANSFER_READ \| WRITE` | a kernel, then the readback of its output |
| transfer → transfer | `TRANSFER` / `TRANSFER_WRITE` | `TRANSFER` / `TRANSFER_READ \| WRITE` | two copies in a row |

The previous command may be in an earlier batch, because a barrier covers everything submitted to
the queue before it. The end of every batch adds a barrier to `HOST` / `HOST_READ`, so after a
timeline wait the host can read mapped memory. Host writes into mapped memory first wait for the
GPU work that uses the buffer. `vkQueueSubmit` makes them visible to later work.

Every command waits for the writes of the one before it, so the stream runs in order. It does not
track which buffers each command touches, so two independent dispatches are serialized as well. A
finer version would leave those barriers out. `Stream::stats()` counts the barriers of each kind,
along with dispatches, transfers, submits and host waits. The tests check those counters.

## The minimal API: upload, record, submit, readback

`backends/vulkan/api.hpp` drives the GPU on raw device buffers, without Tensors. It is meant for
tests, demos and multi-kernel pipelines that want one explicit submit.

```cpp
#include "backends/vulkan/api.hpp"
using namespace mensurflow;

vk::Device& gpu = vk::device(0);
vk::Stream& stream = gpu.stream();

vk::DeviceBuffer a = vk::upload(gpu, host_a);      // 1. upload (allocate + host -> GPU)
vk::DeviceBuffer b = vk::upload(gpu, host_b);
vk::DeviceBuffer d = vk::allocate(gpu, n * sizeof(float));

struct Axpby { std::uint32_t n, a_offset, b_offset, d_offset; float alpha, beta; };
vk::record(stream, vk::shaders::axpby, vk::groups_1d(n, 256),   // 2. record: nothing runs yet
           {vk::in(*a), vk::in(*b), vk::out(*d)}, Axpby{n, 0, 0, 0, 1.0f, 1.0f}, {256});

vk::Completion done = vk::submit(stream);          // 3. submit: one vkQueueSubmit, no wait
/* ... the CPU keeps working ... */
done.wait();                                       //    explicit wait (done.ready() never blocks)
std::vector<float> out = vk::readback<float>(stream, *d, n);   // 4. readback
```

| Step | Function | What happens |
|---|---|---|
| Upload | `vk::upload(device, vector)`, `vk::upload(stream, buffer, ptr, count)` | Unified memory: waits for GPU work on the buffer, then `memcpy`. Discrete GPU: `memcpy` into a staging buffer and record a copy (transfer). |
| Record | `vk::record(...)` (a dispatch), `vk::record_copy(...)` (a GPU-side copy) | Recorded into the open batch, with the barrier from the table above. Nothing is submitted and the host never waits. |
| Submit | `vk::submit(stream)` → `vk::Completion` | One `vkQueueSubmit` of the open batch. Returns at once. |
| Wait | `Completion::wait()`, `Completion::ready()` | Blocks on the timeline semaphore, or polls it without blocking. |
| Readback | `vk::readback<T>(stream, buffer, count, offset)` | Waits for everything recorded so far, then copies out (`memcpy`, or a recorded copy into a readback buffer). |

**Lifetimes.** A `DeviceBuffer` is a `shared_ptr`. Dropping it while recorded work still uses it is
safe: the memory goes back to the pool stamped with `last_use` (next section). Descriptor sets
belong to their batch's descriptor pool. That pool is reset only when the batch is recorded again,
which happens after the timeline has passed it. Pipelines are cached for the life of the device.

`shaders/axpby.comp` (`d = alpha a + beta b`) is the example kernel. It is bounds-checked, so the
partial last workgroup returns early, and each invocation works in local temporaries. Tensor ops do
not use it, so it is not registered with the dispatcher.

## Tracing what the backend does

With `-DMENSURFLOW_ENABLE_TRACING=ON` (the observability build), the backend adds its own spans under the
library's. Each span records how many bytes it moved, and its *detail* text says what happened:

| Span | Where | What its detail says |
|---|---|---|
| `vk::allocate` / `vk::release` | `memory.cpp`, a tensor's buffer | Reused from the pool or newly allocated; the bucket; mapped (unified) or device-local; whether the GPU still uses it |
| `vk::upload` | `Stream::copy_h2d` | `memcpy` into mapped memory (and whether it first waited), or a staging copy recorded into batch N with its barrier |
| `vk::dispatch` | `Stream::launch` | Shader, workgroups, buffers, the batch it was recorded into, the barrier before it |
| `vk::compile pipeline` | `PipelineRegistry::get`, on a miss only | Shader and specialization constants: the one-time cost of a new tile configuration |
| `vk::open batch` | `Stream::open_batch` | The batch number; a new or reused command buffer, or a wait because all 8 were in flight |
| `vk::copy` / `vk::fill` | `Stream::copy`, `fill_zero` | GPU-side transfer and its barrier |
| `vk::submit` | `submit_open` | The batch's dispatch and transfer counts; the timeline value it will signal |
| `vk::wait` | `wait_locked`, only when the host blocks | The value waited for and how far the GPU had got. The span's length is GPU time the host could not hide |
| `vk::readback` | `Stream::copy_d2h` | Submit, wait and `memcpy`, or a copy into a readback buffer |
| `gpu:<shader>`, `gpu:upload`, `gpu:readback`, `gpu:copy`, `gpu:fill` | GPU timestamps, on the lane `GPU vulkan:<i>` | When the GPU itself ran the command, with the batch it was in |

All `vk::` spans are host time. Because a dispatch is only recorded, its `vk::dispatch` span takes a
microsecond, and the GPU's work hides inside a later `vk::wait`. The `gpu:` spans show that work directly:

- **Recording.** While a collector listens, the stream writes a `vkCmdWriteTimestamp` before and after every
  command, into a query pool that belongs to the batch.
- **Reading.** When the batch has finished, the stream reads the timestamps (`vkGetQueryPoolResults`).
  That happens after a wait, or before the command buffer is reused.
- **Placing.** One pair of readings, "GPU clock now" (`VK_KHR_calibrated_timestamps`) bracketed by two
  `steady_clock` readings, converts GPU ticks to host time. The spans therefore line up with the host's.
- **Cost.** Without tracing compiled in, none of this exists. With tracing but no collector, it is one
  check per command. Setting `MENSURFLOW_VULKAN_GPU_TIMESTAMPS=0` turns it off; on the M3 Pro the host's
  waits were the same with and without it.

In the GPU chain, a `gpu:matmul` span is about 250–370 µs, while the `vk::wait` around both matmuls is about
1 ms. The difference is the driver's latency to start the work and to signal its end, not computation.

The *GPU chain* program in the observability tool (`observe program --name gpu_chain`) shows the whole picture.
Each iteration has three uploads and two dispatches recorded into one batch, with a compute → compute barrier
between them. Then come one submit, one wait and one readback of E; C never crosses to the host. The first
iteration also shows the pipeline compile (about 5 ms); later ones reuse pool memory and command buffers.

## Memory: why `last_use` exists

A tensor can die on the host while the GPU still has queued work that reads it. Every
`VulkanBuffer` therefore remembers `last_use`, the batch that last touched it. When the tensor dies,
its allocation goes back to the pool stamped with that number:

- **Another tensor may reuse it immediately.** Its GPU work is recorded later on the same queue,
  so it runs after the old work anyway. This is the same rule as PyTorch's CUDA caching allocator.
  The first version of this pool waited for the GPU to finish first. Because batches are submitted
  lazily, the GPU had not started yet, and a chain of 600 matmuls made 513 fresh allocations.
  `vulkan_test` checks for that now.
- **The host waits first.** On unified memory a host write is a `memcpy` into mapped memory, so it
  waits until the timeline reaches `last_use`. That is also why `host_ptr()` is always null: Tensor
  would read it without waiting.
- **The driver gets memory back only after the timeline has passed `last_use`.**

Sizes are rounded to buckets (powers of two up to 1 MiB, then multiples of 2 MiB). Up to 1 GiB of
freed memory is cached.

## Adding a kernel

Take ReLU as an example.

1. `src/backends/vulkan/shaders/relu.comp`:

   ```glsl
   #version 450
   #extension GL_GOOGLE_include_directive : require
   #include "common.glsl"
   layout(local_size_x_id = 0) in;
   MF_INPUT(0, float, x)
   MF_OUTPUT(1, float, y)
   layout(push_constant) uniform Params { uint n, x_offset, y_offset; } p;
   void main() {
       const uint i = gl_GlobalInvocationID.x;
       if (i < p.n) y[p.y_offset + i] = max(x[p.x_offset + i], 0.0);
   }
   ```

2. Add `relu` to `MENSURFLOW_VULKAN_SHADERS` in `CMakeLists.txt`. It becomes
   `vk::shaders::relu`.

3. `src/backends/vulkan/ops/relu.cpp`:

   ```cpp
   struct ReluParams { std::uint32_t n, x_offset, y_offset; };

   void relu_kernel(const detail::OpArgs& args, detail::Stream& stream) {
       const Tensor& x = args.inputs[0];
       const Tensor& y = args.outputs[0];
       const ReluParams params{u32(x.numel()), offset(x), offset(y)};
       launch(stream, shaders::relu, groups_1d(x.numel(), 256), {in(x), out(y)}, params, {256});
   }

   void register_relu(detail::Dispatcher& d, const DeviceCaps&) {
       d.register_kernel({detail::OpId::Relu, DeviceType::Vulkan, DType::F32}, relu_kernel);
   }
   ```

4. Declare `register_relu` in `ops/ops.hpp`, call it from `VulkanBackend::register_kernels`, and
   add the `.cpp` to the backend's sources in `CMakeLists.txt`.

That is all. The op appears in the dashboard's `vulkan:0` column, and `Execution::GPU` on Vulkan
tensors uses it.

Rules for shaders: never `return` before a `barrier()`; bounds-check every load and store; index
with `uint` (the C++ side rejects larger sizes through `u32`); grids larger than
`caps().max_group_count` need a grid-stride loop.

## The matmul

`shaders/matmul.comp` is a shared-memory tiled GEMM with a register micro-tile:

- A workgroup computes a `BM x BN` tile of C, stepping through k in slices of `BK`. Its threads copy
  a `BM x BK` slice of A and a `BK x BN` slice of B into shared memory, synchronise, and multiply.
- Each of the `(BM/TM) * (BN/TN)` threads keeps `TM x TN` results in registers. Each step of k costs
  `TM + TN` shared-memory loads for `TM * TN` FMAs.
- The micro-tile is interleaved, not blocked: thread `(tr, tc)` owns rows `tr + i*BM/TM`. Neighbouring
  threads then read neighbouring shared-memory words and write neighbouring words of C.
- The A slice is stored transposed, with one word of padding per row, so the copy does not hit one
  shared-memory bank repeatedly.

The tile shape `bm, bn, bk, tm, tn` is tunable. The default is `64, 64, 16, 4, 4` (256 threads).
The auto-tuner searches 16 to 128 for the tile, 8 to 32 for the depth, and 1 to 8 for the micro-tile,
keeping only shapes that fit the device's thread and shared-memory limits.

Measured on an M3 Pro through MoltenVK, with the dashboard's runner (`observe run`, median, float32,
square matrices):

| N | Vulkan (default tile) | Metal (simdgroup, tuned) |
|---:|---:|---:|
| 512 | 0.32 ms, 835 GFLOP/s | 0.26 ms, 1028 GFLOP/s |
| 1024 | 1.56 ms, 1376 GFLOP/s | 0.99 ms, 2179 GFLOP/s |
| 2048 | 12.8 ms, 1339 GFLOP/s | 6.86 ms, 2505 GFLOP/s |

The Metal kernel uses simdgroup matrix instructions. The Vulkan equivalent is
`VK_KHR_cooperative_matrix`, which is the natural next variant on NVIDIA, AMD and Intel.
Vectorised `vec4` loads and double-buffered shared memory are the other usual steps.

## Asja's integrated A/B-to-matmul and independent-D demo

`vulkan_test --fork-join-demo --require-validation` runs the December 15 plan's
GPU-resident workflow on two rectangular cases crossing 64x64x16 tile boundaries.
The existing axpby shader produces separate A and B buffers consumed directly by
the existing tiled matmul C; D uses separate buffers. Four dispatches are recorded
without a host wait or intermediate readback, then one explicit flush submits the
compute batch. CPU reference preparation follows submission; final C and D are
checked against CPU references. Upload/readback transfer submissions are reported
separately. The strict option requires a device and synchronization validation.

The default Vulkan test suite also exercises these cases. See the
[validated RTX 3060 run and reproduction command](benchmarks/asja-rtx3060-vulkan-2026-12-13.md)
for bindings, shapes, counters, validation output and Vedad's handoff. Vedad's
[independent RX 5700 rerun](benchmarks/vgastan-rx5700-2026-12-13-vulkan-rerun.md) reproduced it
exactly and added a third case, `1x65x257` (one live row of the 64-row tile, 16 full K slices plus
one).

## Standalone workgroup reduction

`vulkan_test --workgroup-sum --require-validation` isolates the shared-memory reduction.
It also runs as part of both Vulkan CTest entries. Enable validation with
`MENSURFLOW_VULKAN_VALIDATION=1` and use `MENSURFLOW_VULKAN_STAGING=1` to exercise
staging transfers on unified-memory devices.

`shaders/workgroup_sum.comp` reads F32 values from binding 0 and writes one F32
partial sum per workgroup to binding 1. The push constant `n` is the logical
input length. Dispatch `ceil(n / 64)` groups along X and allocate that many
output elements. Each 64-invocation workgroup reduces its contiguous chunk in
`shared` memory. Invocations beyond `n` contribute zero and reach every barrier.

The test sums the same chunks on the CPU with input starting at `-63` and
increasing by one. It compares every output exactly. The physical input buffer
contains nonzero padding beyond the logical end to catch accidental reads.

| Input length | Active invocations in the final group | Expected partial sums |
|---:|---:|---|
| 128 | 64 | -2016, 2080 |
| 129 | 1 | -2016, 2080, 65 |
| 141 | 13 | -2016, 2080, 923 |

All three cases matched on Intel HD Graphics 520 on Windows with Khronos
validation layer 1.4.363 and synchronization validation enabled. The standalone
test passed with unified memory and forced staging. Both Vulkan CTest entries
passed on the same setup.

## Building, testing, debugging

- **Build.** CMake builds the backend when it finds `vulkan/vulkan.h` and `glslc`
  (`-DMENSURFLOW_VULKAN=AUTO|ON|OFF`). On macOS: `brew install vulkan-headers vulkan-loader
  molten-vk shaderc`. Elsewhere, install the Vulkan SDK.
- **CPU-only builds.** Without the Vulkan headers or `glslc`, `AUTO` (the default) configures with
  the backend disabled. No Vulkan file is compiled and nothing needs the SDK. `ON` stops with an
  error that says what is missing.
- **Test.** `ctest -R vulkan` runs `vulkan_test` twice. `vulkan_test` covers transfers, matmul on
  many shapes and views, eight tile shapes, and a 600-dispatch chain (several batches, buffer
  reuse). It also covers the minimal API with its stream counters, every barrier direction, and a
  buffer dropped while recorded work still reads it. `vulkan_test_staging` runs the same tests with
  `MENSURFLOW_VULKAN_STAGING=1`. CTest sets `MENSURFLOW_VULKAN_VALIDATION=1`, and both fail on any
  validation error. Install `vulkan-validationlayers` to make that check real.
- **Synchronization validation.** With validation on, the layer also runs its synchronization
  checks, which report read-after-write and write-after-read hazards between commands. To confirm
  they work, we disabled the barriers: the layer reported read-after-write hazards and the results
  were wrong. With the barriers in place it reports nothing. On Windows (RX 5700, layer 1.4.363),
  removing only the compute -> compute barrier made the fork/join demo's C wrong while the layer
  reported **nothing** with its default settings. With
  `VK_KHRONOS_VALIDATION_SYNCVAL_SHADER_ACCESSES_HEURISTIC=true` (SPIR-V analysis of shader
  accesses) it reported the two read-after-write hazards, on the matmul's bindings 0 and 1. CTest
  therefore sets that variable next to `MENSURFLOW_VULKAN_VALIDATION=1`
  ([details](benchmarks/vgastan-rx5700-2026-12-13-vulkan-rerun.md)). On MoltenVK, layer 1.4.363 crashes
  inside these checks in `vkDeviceWaitIdle` and `vkQueueWaitIdle`. Device teardown therefore waits
  on the stream's timeline instead, which gives the same guarantee for its one queue.
- **Environment.** `MENSURFLOW_VULKAN_VALIDATION=1` turns on the validation layer, including
  synchronization validation. `MENSURFLOW_VULKAN_STAGING=1` keeps tensor memory unmapped even on
  unified memory, so uploads and readbacks take the discrete-GPU path.
  `MENSURFLOW_VULKAN_VERBOSE=1` prints why Vulkan is unavailable. `MENSURFLOW_VULKAN_ALLOW_CPU=1`
  allows CPU implementations such as lavapipe. `MENSURFLOW_VULKAN_LOADER=<path>` picks the loader.
  On Windows the build no longer compiles in the path CMake found: that is the SDK's import library
  `vulkan-1.lib`, and loading it raised a modal "Bad Image" (0xc000012f) popup in every Vulkan test.
  The loader is `vulkan-1.dll` by name. `-DMENSURFLOW_VULKAN_LOADER=...vulkan-1.dll` is no longer
  needed.
  `MENSURFLOW_DEVICE=vulkan:0` makes Vulkan the default device.
- **Dashboard.** `vulkan:0` shows up as a column of the Kernels table, a row on each op page, a
  sweep device and an autotune target. Nothing in `observability/` names the backend except its
  colour.
