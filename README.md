# Mensurflow

Mensurflow is a C++17 tensor and numerical-kernel library.

It provides a common `Tensor` API, device selection, backend dispatch, CPU
kernels, and optional CUDA, Metal and Vulkan integrations.

## Current status

| Area | Status |
|---|---|
| Tensor API | Implemented |
| CPU backend | Implemented |
| CUDA backend | Optional; partial |
| Metal backend | Optional; partial and hardware validation pending |
| Vulkan backend | Optional; matmul and transfers ([docs/VULKAN.md](docs/VULKAN.md)) |
| Graph runtime | Partial; CPU reverse-mode autograd |
| Autograd and training | CPU float32 training path implemented |
| Mixed precision | Planned |

The current implementation is primarily a float32 tensor library. GPU support
varies by operation and backend.

## Requirements

- CMake 3.20 or newer
- A C++17 compiler
- OpenMP is optional
- CUDA Toolkit is optional
- Metal and MPSGraph are optional and available only on macOS
- Vulkan is optional: the Vulkan headers and `glslc` at build time (Vulkan SDK, or on macOS
  `brew install vulkan-headers vulkan-loader molten-vk shaderc`), a Vulkan 1.2 driver at run time

## Build and test

### Windows

Use an x64 Visual Studio Developer Command Prompt:

```powershell
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --config Release
ctest --test-dir build-release -C Release --output-on-failure
```

### Linux and macOS

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --config Release
ctest --test-dir build-release --config Release --output-on-failure
```

For a deterministic CPU-only build:

```powershell
cmake -S . -B build-cpu `
  -DCMAKE_BUILD_TYPE=Release `
  -DMENSURFLOW_CUDA=OFF `
  -DMENSURFLOW_METAL=OFF
```

The available CMake options are:

| Option | Values | Default |
|---|---|---|
| `MENSURFLOW_CUDA` | `AUTO`, `ON`, `OFF` | `AUTO` |
| `MENSURFLOW_METAL` | `AUTO`, `ON`, `OFF` | `AUTO` |
| `MENSURFLOW_VULKAN` | `AUTO`, `ON`, `OFF` | `AUTO` |
| `MENSURFLOW_OPENMP` | `ON`, `OFF` | `ON` |
| `MENSURFLOW_NATIVE` | `ON`, `OFF` | `OFF` |
| `MENSURFLOW_TORCH_BENCHMARK` | `ON`, `OFF` | `OFF` |
| `MENSURFLOW_ENABLE_TRACING` | `ON`, `OFF` | `OFF` |

`AUTO` enables a backend when its development SDK is found. `ON` requires the
backend SDK and fails configuration when it is unavailable. `OFF` disables the
backend.

CPU kernels live in `src/backends/cpu/ops/{blas,elementwise,reduction}/`. Most
use a loop marked with `MENSURFLOW_PARALLEL_FOR`, which splits it across threads
in an OpenMP build and does nothing otherwise; `matmul`, `max`, and `min` have a
separate sequential and parallel version. `MENSURFLOW_NATIVE=ON` enables
machine-specific compiler optimizations and should not be used for portable
builds.

## Public API

Include the umbrella header:

```cpp
#include "mensurflow/mensurflow.hpp"
```

Example:

```cpp
#include "mensurflow/mensurflow.hpp"

#include <iostream>

int main() {
    using namespace mensurflow;

    const auto x = Tensor::from_vector<float>({1.0f, 2.0f, 3.0f}, {3});
    const auto y = Tensor::from_vector<float>({10.0f, 20.0f, 30.0f}, {3});
    const Tensor result = add(x, y);

    for (float value : result.to_vector<float>()) {
        std::cout << value << ' ';
    }
}
```

Expected output:

```text
11 22 33
```

Results are out-of-place and inputs are not modified, and a result is always on
its inputs' device. Every operation takes an optional last argument saying where
it runs:

```cpp
Tensor r = dot(x, y, Execution::GPU); // CPU, GPU, or Auto (the default)
```

- `Execution::CPU` runs on the CPU.
- `Execution::GPU` runs on the GPU the inputs live on, otherwise the first
  available CUDA, Metal or Vulkan device.
- `Execution::Auto` (the default) runs where the inputs live.

Data moves only when the program moves it, so every transfer is a visible line
of code ([`transfer.hpp`](include/mensurflow/transfer.hpp)):

```cpp
Tensor w = weights.to(gpu);                  // host -> GPU
Tensor y = matmul(x.to(gpu), w);             // runs on the GPU; y stays there
std::vector<float> out = y.to_vector<float>(); // GPU -> host
```

- `.to()` to the device a tensor is already on copies nothing and returns the
  same memory.
- An `Execution` that names another device than the inputs' throws
  `TransferRequired`, and its message names the `.to(...)` to write.
- `set_transfers(Transfers::Implicit)` (or `MENSURFLOW_TRANSFERS=implicit`)
  brings back the older automatic copies. Those are counted and traced as
  `implicit transfer`.
- `transfer_stats()` counts every move.

Kernels with tunable settings tune themselves while the program runs. Call
`mensurflow::init(argc, argv)` and run with `--mf-autotune` once; later runs
read the results ([`autotune.hpp`](include/mensurflow/autotune.hpp),
[`examples/online_autotune.cpp`](examples/online_autotune.cpp)).

## Supported operations

### BLAS-style operations

- `dot`
- `matvec`
- `gemv`
- `matmul`
- `argmax`
- `axpy`
- `bias_add`
- `gemm`
- `copy`

### Reductions

- `sum` — full-tensor sum; an empty tensor returns zero
- `mean` — full-tensor arithmetic mean; empty tensors are invalid
- `max` — full-tensor maximum; empty tensors are invalid
- `min` — full-tensor minimum; empty tensors are invalid
- `prod` — full-tensor product; empty tensors return one
- Axis reductions support `sum`, `mean`, and `max` with `keepdim`

### Training (CPU float32)

- Reverse-mode autograd with `requires_grad`, `grad`, `zero_grad`, and `backward`
- Differentiable elementwise operations, reductions, `matmul`, and `bias_add`
- General `gemm` with scaling and transpose flags

The training path is currently CPU-only. The parameter update is written with the operations
above; see `examples/mlp_xor.cpp`.

### Softmax, losses and attention (CPU float32)

- `softmax`, `log_softmax` along any axis, numerically stable, with `softmax_backward` and
  `log_softmax_backward`
- `cross_entropy` (logits and int64 labels, fused log-softmax and NLL), `mse_loss`,
  `binary_cross_entropy_with_logits`, each with a `*_backward` op and a `Reduction` of `None`,
  `Sum` or `Mean`
- `attention(q, k, v, mask, causal)`: naive scaled dot-product attention from two batched GEMMs and
  a masked softmax (forward only)

All of them except `attention` record autograd. Conventions (masked rows, reductions, stability)
are in [KERNELS.md](docs/KERNELS.md#cpu-softmax-losses-and-attention).

### Elementwise operations

- `add`
- `sub`
- `mul`
- `div`
- `neg`
- `abs`
- `square`
- `relu`
- `leaky_relu`, `gelu` (exact and tanh approximation), `silu`, `elu`, `softplus`
- `sqrt`
- `exp`
- `sigmoid`
- `log`, `rsqrt`, `tanh`, `sin`, `cos`, and `reciprocal`
- `pow`, `minimum`, and `maximum`

The five CPU float32 activations `leaky_relu`, `gelu`, `silu`, `elu`, and `softplus` provide forward
execution and share a portable parallel loop. Parameters and numeric conventions are described in
[KERNELS.md](docs/KERNELS.md#cpu-elementwise-behavior).

`eq`, `ne`, `lt`, `le`, `gt`, and `ge` compare F32 tensors and return Bool masks. `where(mask, x, y)`
selects F32 values using a Bool mask; all three inputs broadcast. These operations use ordinary
C++/OpenMP CPU loops. `where` provides forward execution only. See
[KERNELS.md](docs/KERNELS.md#cpu-elementwise-behavior) for Bool storage and numeric conventions.

`cast(x, dtype)` converts among CPU F32, I32, F16 and BF16 with nearest-even floating rounding.
It returns a fresh contiguous tensor and supports views. See
[KERNELS.md](docs/KERNELS.md#cpu-elementwise-behavior) for integer conversion rules and 16-bit storage.

`matvec` and `matmul` currently have CPU implementations only. Asking for an
execution device that has no kernel for an operation throws `NotImplemented`;
the library does not silently run it somewhere else.

## Tensor operations

The current `Tensor` API includes:

- Construction with `Tensor::empty` and `Tensor::from_host`
- Typed construction with `Tensor::from_vector`
- Device transfer with `Tensor::to`
- Host transfer with `copy_to_host` and `to_vector`
- Scalar reads with `item`
- Views with `transpose`, `slice`, `expand`, `unsqueeze`, and `view`
- Value constructors with `zeros`, `ones`, `full`, `constant`, `eye`, and
  their `*_like` variants
- Packing non-contiguous data with `contiguous`
- Metadata queries for shape, strides, dtype, device, dimensions, and size

Views share storage and do not copy data. Operations that require contiguous
inputs create packed copies internally.

## Devices and backend selection

```cpp
auto selected = default_device();
auto devices = list_devices();

Tensor x = Tensor::empty({1024}, DType::F32, selected);
```

`Device` values use a device type and index, for example `cpu`, `cuda:0`, or
`metal:0`. `default_device()` uses the first available backend according to the
library's selection policy. CPU is always available.

The `MENSURFLOW_DEVICE` environment variable overrides automatic selection:

```text
MENSURFLOW_DEVICE=cpu
MENSURFLOW_DEVICE=cuda:0
MENSURFLOW_DEVICE=metal:0
```

An explicitly selected unavailable device produces an error. The library does
not silently redirect an operation to another device.

## Backend coverage

| Operation family | CPU | CUDA | Metal | Vulkan |
|---|---:|---:|---:|---:|
| Basic elementwise arithmetic | Yes | Partial | Partial | No |
| Unary elementwise operations | Yes | `relu` only (GPU run pending) | No | No |
| `dot` | Yes | Yes | Implemented, hardware validation pending | No |
| `matvec` | Yes | No | No | No |
| `matmul` | Yes | No | Yes | Yes (tunable) |
| `argmax` | Yes | No | No | No |
| Tensor transfers | Yes | Yes | Yes | Yes |

GPU-specific capabilities depend on the SDK, driver, and hardware available at
runtime.

## Testing

Run the complete configured test suite with:

```powershell
ctest --test-dir build-release -C Release --output-on-failure
```

CPU tests run on every supported build. GPU-specific tests run only when the
corresponding backend and hardware are available. A skipped GPU test does not
count as GPU correctness evidence.

The GitHub Actions workflow in
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs CPU-only Release
configure, build, and CTest checks on Ubuntu and Windows.

## Benchmarks

Benchmarks are built with the project and measure the current tensor and CPU
kernel implementations:

- `elementwise_benchmark`
- `dot_benchmark`
- `matvec_benchmark`
- `matmul_benchmark`
- `reduction_benchmark`
- `argmax_benchmark`
- `cpu_parallel_benchmark`
- `selection_benchmark`

The optional `activation_torch_benchmark` compares the CPU activations with native C++ ATen calls.
It requires LibTorch and `MENSURFLOW_TORCH_BENCHMARK=ON`; setup and paired-run commands are in
[BENCHMARKING.md](docs/BENCHMARKING.md#comparing-activations-against-pytorch).

Build the benchmark targets with:

```powershell
cmake --build build-release --config Release
```

Run the end-to-end training example with:

```powershell
cmake --build build-release --config Release --target mlp_xor
.\build-release\Release\mlp_xor.exe
```

Use Release builds for meaningful timings. Compare benchmark runs using the
same machine, compiler, build type, thread count, and tensor shapes.

Benchmark results and instructions are documented in
[`docs/benchmarks/README.md`](docs/benchmarks/README.md).

## Observability dashboard

`observability/` holds the team's dashboard, which you open in a browser. It has three pages:
- **Kernels:** run every kernel every way it is implemented (CPU sequential, SIMD and threaded; Metal, MPSGraph,
  CUDA, Vulkan).
- **Programs:** trace demo programs.
- **Benchmarks:** race both against PyTorch.

Each kernel also has a page with its signature (input parameters in blue, tunable ones in green), the team's
times, its history, and a grid auto-tuner with a live heatmap.

Results go to the team's shared Neon Postgres database, under the person who ran them. Without a database they
stay in a local file.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMENSURFLOW_ENABLE_TRACING=ON   # macOS + Homebrew libomp: -DOpenMP_ROOT=/opt/homebrew/opt/libomp
cmake --build build --target observe observe_scalar
python3 -m venv observability/.venv
observability/.venv/bin/pip install -r observability/requirements.txt          # + requirements-bench.txt for PyTorch
observability/.venv/bin/python observability/serve.py --migrate                 # once
observability/.venv/bin/python observability/serve.py                           # http://localhost:8765
```

On Windows the venv's Python is `observability\.venv\Scripts\python`. The database URL comes from `.env`
(`neon init` writes it; it is git-ignored).

To add a demo program, drop one file into `observability/programs/`. Everything else (pages, timing rules, the
database schema, how the PyTorch comparison is kept fair) is described in
[observability/README.md](observability/README.md).

## Formatting

The project uses `.clang-format` for C++, CUDA, and Objective-C++ sources.
Configure and build the formatting target when `clang-format` is available:

```powershell
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --target format
```

The tracked pre-commit hook can be enabled with:

```powershell
git config --local core.hooksPath .githooks
```

The hook formats staged source files. Documentation-only changes do not require
formatting.

## Project layout

```text
include/mensurflow/       Public headers
src/core/                 Tensor, device, shape, storage, and dispatcher
src/ops/                  Validation and public operation dispatch
src/backends/cpu/         CPU implementations
src/backends/cuda/        CUDA backend
src/backends/metal/       Metal backend
src/backends/vulkan/      Vulkan backend (core/ plumbing, ops/ kernels, shaders/ GLSL)
tests/                    Correctness tests
benchmarks/               Performance benchmarks
observability/            Tracing collector, runner and browser dashboard
docs/plan/                Architecture and future roadmap
```

## Roadmap

The detailed plans are:

- [`docs/plan/FINAL_PLAN.md`](docs/plan/FINAL_PLAN.md): **the plan for the finished library**: optimal kernels, infrastructure, per-call auto-tuning, PyTorch-like API and same-vendor benchmarks, scoped to the 11 BLAS kernels first
- [`docs/plan/ARCHITECTURE.md`](docs/plan/ARCHITECTURE.md)
- [`docs/plan/KERNELS_ROADMAP.md`](docs/plan/KERNELS_ROADMAP.md)
- [`docs/plan/VULKAN_DESIGN.md`](docs/plan/VULKAN_DESIGN.md)
- [`docs/plan/ONLINE_AUTOTUNING.md`](docs/plan/ONLINE_AUTOTUNING.md): tuning while the program runs (`--mf-autotune`), with no wrappers; the framework is in place, the search and GPU timing are next
- [`docs/plan/SCHEDULING.md`](docs/plan/SCHEDULING.md): the GPU scheduling contract: dependency levels instead of a barrier per command, buffer renaming, and how to measure overlap
- [`docs/plan/MEMORY_REUSE.md`](docs/plan/MEMORY_REUSE.md): buffers as registers: pools on every backend (CUDA to be measured), `memory_stats`, and a liveness analyser (`plan_memory`) with a Memory panel on the Programs page
- [`docs/plan/GPU_MEMORY.md`](docs/plan/GPU_MEMORY.md): plan for GPU out-of-memory handling and memory statistics
- [`docs/plan/ADVANTAGES.md`](docs/plan/ADVANTAGES.md): where this library can do better than PyTorch and TensorFlow
- [`docs/plan/OBSERVABILITY_REWRITE.md`](docs/plan/OBSERVABILITY_REWRITE.md): the new dashboard: shared Neon results per person, Kernels / Programs / Benchmarks (vs PyTorch) views, grid autotune UI
- [`docs/VULKAN.md`](docs/VULKAN.md): the Vulkan backend as built, with an architecture diagram
- [`docs/AUTOTUNING.md`](docs/AUTOTUNING.md): tuning kernel settings for an algorithm (`mf::Tuner`)

The next implementation milestones are:

1. Add an end-to-end dense-inference example and coverage tests.
2. Decide whether optional GEMM parameters (`alpha`, `beta`, and transpose
   flags) are needed before backend work.
3. Improve CPU GEMM and reduction performance.
4. Port more kernels to the Vulkan backend (elementwise, reductions, softmax).
5. Add graph execution, neural-network layers, and autograd.
