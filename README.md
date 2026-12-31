# mensurflow

A C++ library of BLAS and ML kernels that runs on the CPU, CUDA, Apple GPUs (Metal) and any Vulkan GPU, with
an API that reads like PyTorch. This is the `rewrite` branch: the library is being rebuilt from an empty tree,
one package at a time. The original code stays on `main`.

- [`docs/FINAL_PLAN.md`](docs/FINAL_PLAN.md): what the finished library looks like, and the order of work.
- [`docs/LIBRARY_DESIGN.md`](docs/LIBRARY_DESIGN.md): how the API is designed for its users.
- [`docs/CODE_STYLE.md`](docs/CODE_STYLE.md): how the code inside is written.
- [`client/README.md`](client/README.md): the example programs, in C++ and Python, and the API they assume.

## What exists so far

| Package | Public header | What it does |
|---|---|---|
| `src/tensor/` | `include/mensurflow/tensor.hpp` | `Tensor` (shape, strides, shared storage), creating, reading, `transpose`, `contiguous` |
| `src/device/` | `include/mensurflow/device.hpp` | devices, `list_devices`, `best_device`, the default device, `init` (`--device`) |
| `src/backends/cpu/`, `cuda/`, `metal/`, `vulkan/` | none (internal) | detecting the hardware; the kernels come next |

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
| make | the `make` shortcuts below (CMake works without it) | comes with Xcode's tools | `build-essential` | not needed: use the `cmake` commands |
| Vulkan headers and loader | finding Vulkan GPUs (without them the build skips Vulkan) | `brew install vulkan-headers vulkan-loader molten-vk` | `sudo apt install libvulkan-dev` | the [Vulkan SDK](https://vulkan.lunarg.com/) |
| [uv](https://docs.astral.sh/uv/) | running the Python versions of the client programs | `brew install uv` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` | `winget install astral-sh.uv` |
| clang-format | the formatting pre-commit hook | `brew install clang-format` | `sudo apt install clang-format` | ships with Visual Studio |

**No GPU SDK is needed to build.** GPU drivers are loaded at run time, so one build runs on machines with and
without a GPU:
- **CUDA:** only the NVIDIA driver; no CUDA toolkit.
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
