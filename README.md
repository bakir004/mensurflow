# mensurflow

A C++ library of BLAS and ML kernels that runs on the CPU, CUDA, Apple GPUs (Metal) and any Vulkan GPU, with
an API that reads like PyTorch. This is the `rewrite` branch: the library is being rebuilt from an empty tree,
one package at a time. The original code stays on `main`.

- [`docs/FINAL_PLAN.md`](docs/FINAL_PLAN.md): what the finished library looks like, and the order of work.
- [`docs/LIBRARY_DESIGN.md`](docs/LIBRARY_DESIGN.md): how the API is designed for its users.
- [`docs/CODE_STYLE.md`](docs/CODE_STYLE.md): how the code inside is written.
- [`docs/COVERAGE.md`](docs/COVERAGE.md): every op on every backend, and how it runs there.
- [`docs/OPS_BENCHMARKS.md`](docs/OPS_BENCHMARKS.md): every op against PyTorch (`uv run client/bench_report.py --suite ops`).
- [`docs/AUTOGRAD.md`](docs/AUTOGRAD.md): autograd on every device (`Var`, `backward`, `sgd_step`/`adam_step`), its tests, and training steps against PyTorch.
- [`client/README.md`](client/README.md): the example programs, in C++ and Python, and the API they assume.

## What exists so far

| Package | Public header | What it does |
|---|---|---|
| `src/tensor/` | `include/mensurflow/tensor.hpp` | `Tensor` (shape, strides, shared storage, dtype: `f32`, `i32`, `i64`, `bool`), creating, reading, `transpose`; where a tensor lives: `device_of`, `to` |
| `src/runtime/` | `device_stats`, `synchronize` in `include/mensurflow/device.hpp` | device copies of storages. Only `to()` moves values to a device (an op with an input elsewhere is an error naming the fix), results stay on the GPU, a host read downloads once; the moving functions are listed in `include/mensurflow/tensor.hpp`. Streams: GPU ops return without waiting and go to the GPU together; the host waits only to read a value. The scheduler (`schedule.cpp`): a barrier only where an op depends on an earlier one (Vulkan; `configure(device, {.schedule = false})` or `--no-schedule` turns it off). Buffer reuse: a freed buffer goes to a free list by size and the next tensor of that size takes it, also while earlier GPU commands still read it (on Vulkan only buffers over 256 KiB, where a barrier costs less than a new buffer; `{.reuse_buffers = false}` or `--no-reuse` turns it off; `release_unused_memory` gives the kept buffers back). Counts transfers, submissions, waits, barriers, new and reused buffers and GPU memory |
| `src/device/` | `include/mensurflow/device.hpp` | devices, `list_devices`, `best_device`, the default device, `init` (`--device`) |
| `src/ops/blas/` | `include/mensurflow/blas/{dot,gemm,matmul,level1,level2}.hpp` | the controllers: every argument check (shapes, transposes, C, beta, device), each op's own kernel parameters against their value lists, and the dispatch to a backend. `scal`, `asum`, `nrm2`, `gemv`, `matvec`, `ger` and `gemm_strided_batched` are built on them |
| `src/ops/<group>/` | `include/mensurflow/<group>.hpp` | the other ops, below. Each controller checks its arguments and either calls a backend kernel or is built from other ops, so it runs wherever they do |
| `src/autograd/` | `include/mensurflow/autograd.hpp` | reverse-mode autograd: `Var` leaves (`param`, `constant`), ops on Vars under the Tensor ops' names, `backward()`, `NoGrad`, `sgd_step`/`adam_step`. Each backward formula is made of ordinary ops, so gradients stay on the forward's device. Details and benchmarks: [`docs/AUTOGRAD.md`](docs/AUTOGRAD.md) |
| `src/tuning/`, `src/ops/parameters.*`, `src/ops/tuned.*` | `include/mensurflow/tuning.hpp`, `include/mensurflow/kernel.hpp` | auto-tuning, the same for every op. Each op's kernel parameters have fixed value lists (BLAS: `DotKernel`, `GemmKernel`; every other op: `Kernel` with `threads` and `simd` on the CPU, `block` and `items` on our GPU kernels), checked on every call. A call with none set reads the program's tuning file (`configure_tuning({.file = ...})`, `--tuning-file`), keyed by the op's name and its input shapes; `.autotune = true` or `--autotune` searches (systematic, random, genetic, annealing) and writes the entry; on auto it searches every device and records the fastest, which `dot_device()`, `gemm_device()` and `best_device_for(op, shapes)` return. An op built from other ops is tuned as a whole, under its own name |
| `src/backends/cpu/` | none (internal) | detection; `blas/dot.cpp` and `blas/gemm.cpp`, each as a scalar and a SIMD version, both run by OpenMP on 1 or more threads (the four modes). gemm with no mode set runs the system BLAS (`cblas.hpp`: Accelerate, OpenBLAS) when the build has one |
| `src/backends/kernels/` | none (internal) | our GPU kernels, each written once in the subset GLSL, MSL and CUDA share (`prelude.h` maps the language): `map` (every elementwise op and `cast`), `where`, `reduce` (every reduction and arg op), `scan` (cumsum, cumprod), `generate` (arange, random), `offsets`, `gather`, `scatter`, `compact` (masks, `nonzero`, `unique`), `sort` (bitonic) and `radix` (long lines), `search`, `segments` (sorted `segment_sum`), `rows` (softmax, the norms, `var`/`std`: one kernel per row), `conv` (direct and implicit-gemm convolution), `pool` (pooling and upsampling), `triangle` (`tril`, `triu`), `attention` (fused, Apple GPUs' matrix units), and for BLAS on Metal and Vulkan `dot`, `gemv`, `ger` (one pass over A each, where MPS and our gemm shader would do more). Which op runs on what, on every backend: [`docs/COVERAGE.md`](docs/COVERAGE.md). One variant per dtype combination; `src/backends/gpu.cpp` builds each dispatch, `launch.*` in each backend runs it. Index errors found by a kernel are reported when values next come back to the host |
| `src/backends/metal/` | none (internal) | detection; `gemm` through MPS; our kernels compiled from MSL at run time (MPS has none for strided views, reductions, sorting or indexing), so `dot` is a product and a sum |
| `src/backends/vulkan/` | none (internal) | detection; our `gemm` shader (tiled, tunable `bm`/`bn`/`bk`/`tm`/`tn`; a batch runs over the workgroups' z index), and our kernels compiled to SPIR-V by glslc at build time (`cmake/vulkan_kernels.cmake`). i64 and bool kernels need `shaderInt64` and 8-bit storage, which are turned on where the GPU has them |
| `src/backends/cuda/` | none (internal) | detection; `gemm` and `dot` through cuBLAS, our kernels compiled by NVRTC on first use; all loaded at run time (no CUDA SDK or nvcc to build). Not yet run on an NVIDIA GPU (every kernel variant is syntax-checked as CUDA C++) |

**The ops.** "Every device" means the CPU, Metal, Vulkan and CUDA. GPU kernels are f32; the CPU also runs
`i32`, `i64` and `bool` where the op allows them. There is no implicit type promotion: `cast` converts.

| Header | Ops | Devices |
|---|---|---|
| `elementwise.hpp` | about 80 unary and binary maps from one table (`src/ops/elementwise/table.def`): arithmetic, `exp`/`log`/trig, activations (`relu`, `gelu`, `silu`, ...), comparisons, logic, bitwise and shifts (ints), `where`, `cast`, `clamp`, `axpby` | every device, every dtype |
| `movement.hpp` | views (`reshape`, `permute`, `slice`, `select`, `diagonal`, `split`, `broadcast_to`, ...); copies (`contiguous`, `concat`, `stack`, `pad`, `repeat`, `flip`, `roll`, depth/space/batch blocks) | every device |
| `reduction.hpp` | `sum`, `mean`, `prod`, `max`, `min`, `any`, `all`, `var`, `std`, `logsumexp`, `norm`, `normalize`, `softmax`, `log_softmax` over any axes; `argmax`, `argmin`, `cumsum`, `cumprod` | every device |
| `nn.hpp` | `layer_norm`, `rms_norm`, `batch_norm`, `group_norm`, `instance_norm`; losses (`mse`, `huber`, `smooth_l1`, `bce_with_logits`, `kl_div`, `cross_entropy`, `nll`), `accuracy`; `rnn_cell`, `lstm_cell`, `gru_cell`; `attention` (mask, causal) | every device |
| `conv.hpp` | `conv1d`/`conv2d` and their transposes (groups, stride, padding, dilation), max/avg/adaptive/global pooling, nearest and bilinear upsampling | every device (as views, gemms and index ops) |
| `indexing.hpp` | `arange`, `one_hot`, `embedding`, `scatter`, `scatter_reduce`, `index_put`, `slice/select/diagonal_scatter`, masked ops, `nonzero`, `gather_nd`, `scatter_nd`, `unique` | every device; `masked_select`, `nonzero` and `unique` read their result's size back from a GPU |
| `sort.hpp` | `sort`, `argsort`, `searchsorted`, `bucketize`, segment sums, products, maxima and minima | every device |
| `linalg.hpp` | `einsum` (contracted as batched gemms), `pairwise_squared_distances` | every device |
| `random.hpp` | `uniform`, `normal`, `bernoulli`, `randperm`, `dropout`; the `torch.nn.init` initializers. Counter-based, so a seed gives the same values on any machine and device | made on the device asked for (the host by default) |
| `optim.hpp` | `sgd` (momentum, weight decay), `adam`, `adamw`, `clip_grad_norm` | every device |

**The folders mirror each other.** An op declared in `include/mensurflow/<group>/<op>.hpp` has its controller
in `src/ops/<group>/<op>.cpp` and its kernels in `src/backends/<backend>/<group>/<op>.*`, e.g.
`include/mensurflow/blas/gemm.hpp`, `src/ops/blas/gemm.cpp`, `src/backends/cpu/blas/gemm.cpp`.

Programs include one header, `<mensurflow.hpp>`.

## Dependencies

**Required:**

| What | Version | macOS | Ubuntu / Debian | Windows |
|---|---|---|---|---|
| A C++20 compiler | Clang 14+, GCC 11+ or MSVC 2022 | `xcode-select --install` | `sudo apt install build-essential` | Visual Studio 2022 ("Desktop development with C++") |
| CMake | 3.20+ | `brew install cmake` | `sudo apt install cmake` | ships with Visual Studio, or `winget install Kitware.CMake` |

**Optional:**

| What | For | macOS | Ubuntu / Debian | Windows |
|---|---|---|---|---|
| OpenMP | required: the multi-threaded CPU kernels | `brew install libomp` | comes with GCC | comes with Visual Studio |
| A system BLAS | optional: the CPU's default gemm (without one, or with `-DMENSURFLOW_SYSTEM_BLAS=OFF`, our OpenMP kernel) | Accelerate, part of macOS | `sudo apt install libopenblas-dev` | none found automatically: our kernel |
| make | the `make` shortcuts below (CMake works without it) | comes with Xcode's tools | `build-essential` | not needed: use the `cmake` commands |
| Vulkan headers, loader and glslc | the Vulkan backend (without them the build skips Vulkan) | `brew install vulkan-headers vulkan-loader molten-vk shaderc` | `sudo apt install libvulkan-dev glslc` | the [Vulkan SDK](https://vulkan.lunarg.com/) |
| [uv](https://docs.astral.sh/uv/) | running the Python versions of the client programs | `brew install uv` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` | `winget install astral-sh.uv` |
| clang-format | the formatting pre-commit hook | `brew install clang-format` | `sudo apt install clang-format` | ships with Visual Studio |

**No GPU SDK is needed to build.** GPU drivers are loaded at run time, so one build runs on machines with and
without a GPU:
- **CUDA:** the NVIDIA driver finds the GPUs; running ops also needs the CUDA runtime and cuBLAS libraries (`libcudart`, `libcublas`: the CUDA toolkit, or `pip install nvidia-cublas-cu12 nvidia-cuda-runtime-cu12` with them on the library path). Building needs neither.
- **Metal:** part of macOS.
- **Vulkan:** the loader above, and a driver for the GPU (MoltenVK on macOS).

Python's dependencies (PyTorch, NumPy) are in `pyproject.toml`, and `uv` installs them by itself into `.venv/`
on first use. `uv.lock` pins their versions, so everyone compares against the same PyTorch.

## Building and running

```sh
make                                     # configure (first time) and build everything into build/
make test                                # build and run the tests
make run devices                         # build and run client/devices.cpp
make run devices ARGS="--device cpu"     # ... with arguments
make clean                               # delete build/
```

`make run` takes a client file in any spelling: `devices`, `devices.cpp` or `client/devices.cpp`. Arguments
go through `ARGS="..."`, because make would read `--device` as its own option.

Without make (and on Windows):

```sh
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
build/client/devices                     # Windows: build\client\Release\devices.exe
```

Build options (`cmake -S . -B build -D<option>=OFF`):

| Option | Default | What it does |
|---|---|---|
| `MENSURFLOW_NATIVE` | `ON` | compiles our CPU kernels for this machine's CPU (`-march=native`: AVX2 and FMA on x86). Turn it off for a binary that runs on other CPUs |
| `MENSURFLOW_SYSTEM_BLAS` | `ON` | the CPU's default gemm is the system BLAS (Accelerate, OpenBLAS) when one is found |

### The Python versions

Every client program has a PyTorch twin with the same inputs and outputs:

```sh
uv run client/attention.py               # on PyTorch's best device (cuda, then mps, then cpu)
uv run client/attention.py --device cpu
make run attention.py                    # the same, through make
uv run client/compare.py                 # runs both versions of every example and compares the results
```

A C++ program is added to the build (the list in `client/CMakeLists.txt`) once every library function it calls
exists. Until then only its Python version runs; `make run <name>` says so.

## Contributing

Turn on the formatting hook once per clone. It runs clang-format on the C++ files you commit:

```sh
git config core.hooksPath .githooks
```
