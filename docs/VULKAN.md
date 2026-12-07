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

Correctness across commands comes from a barrier before every command: each one waits for every
earlier write, including writes in earlier batches (submission order). A finer version would track
which buffers each command reads and writes, and leave out barriers between independent dispatches.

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

## Building, testing, debugging

- **Build.** CMake builds the backend when it finds `vulkan/vulkan.h` and `glslc`
  (`-DMENSURFLOW_VULKAN=AUTO|ON|OFF`). On macOS: `brew install vulkan-headers vulkan-loader
  molten-vk shaderc`. Elsewhere, install the Vulkan SDK.
- **Test.** `ctest -R vulkan_test` runs transfers, matmul on many shapes and views, eight tile
  shapes, a 600-dispatch chain (several batches, buffer reuse), and checks that the validation
  layer saw no error. CTest sets `MENSURFLOW_VULKAN_VALIDATION=1`; install
  `vulkan-validationlayers` to make that check real.
- **Environment.** `MENSURFLOW_VULKAN_VALIDATION=1` turns on the validation layer.
  `MENSURFLOW_VULKAN_VERBOSE=1` prints why Vulkan is unavailable. `MENSURFLOW_VULKAN_ALLOW_CPU=1`
  allows CPU implementations such as lavapipe. `MENSURFLOW_VULKAN_LOADER=<path>` picks the loader.
  `MENSURFLOW_DEVICE=vulkan:0` makes Vulkan the default device.
- **Dashboard.** `vulkan:0` shows up as a column of the Kernels table, a row on each op page, a
  sweep device and an autotune target. Nothing in `observability/` names the backend except its
  colour.
