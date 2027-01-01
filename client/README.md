# Client examples

ML algorithms written twice: once with our library (`<name>.cpp`) and once with PyTorch (`<name>.py`). Both
versions get exactly the same input and must print the same output.

They serve three purposes:
- **The specification of the API.** The C++ programs were written before the library exists
  ([`LIBRARY_DESIGN.md`](../docs/LIBRARY_DESIGN.md), point 1). The API they use, listed below, is what
  `include/mensurflow.hpp` has to provide.
- **The correctness check.** `compare.py` runs both versions and compares every number.
- **The program benchmarks later.** The same pairs get timed on the same vendor
  ([`FINAL_PLAN.md`](../docs/FINAL_PLAN.md), layer 5).

## The examples

| Example | What it computes | Kernels |
|---|---|---|
| `power_iteration` | the largest eigenvalue of A·Aᵀ | `gemm`, `matvec`, `dot`, `nrm2`, `scal`, `asum` |
| `linear_regression` | gradient descent for least squares | `gemv` (plain and transposed), `dot` |
| `mlp_forward` | softmax(relu(X·W1 + b1)·W2 + b2) | `gemm`, plus `relu` and `softmax` |
| `mlp_train` | 60 SGD steps of a two-layer classifier with autograd | `param`, `backward`, `sgd_step`, `cross_entropy` |
| `attention` | softmax(Q·Kᵀ/√d)·V over 4 heads | `gemm_strided_batched`, plus `softmax` |
| `control` | the low layer: one call on every device, forced tiles, an invalid tile, a tuned call, work kept on the CPU, the counters | `gemm`, `dot`, `nrm2` |
| `blas_bench` | `dot`, `matmul` and three `gemm` variants (trans_b, trans_a, alpha with a bias row) on the CPU at several sizes, over every thread count with SIMD off and on; marks the best setting. `--op`, `--sizes`, `--threads`, `--runs`. C++ only | `dot`, `matmul`, `gemm` |
| `autotune` | auto-tuning from a program's side: `matmul_device()` says where to move the data, the program declares its tuning file (`mensurflow_tuning.txt`, or `--tuning-file`), the calls name no kernel parameters, and `--autotune` makes the first call of each size search every device and write the file; a later run reads it | `configure_tuning`, `matmul_device`, `matmul`, `--autotune` |
| `data_movement` | moving data explicitly: a GPU op with host inputs is rejected with the fix, `to()` uploads twice, a loop of `a = a + a·w` prints `a` each step (one download per print, no upload), and `to(a, cpu())` brings it home; the transfers after each step. Also in Python | `to`, `gemm`, `dot`, `to_vector`, `device_stats` |
| `gpu_runtime` | two programs of matmuls on every GPU, a chain and independent branches, five ways: every result copied back to the host, results kept on the GPU but each op waited for, ops streamed with one wait at the end, streamed with the scheduler, and that with buffer reuse; time, uploads, downloads, submissions, waits, barriers, new and reused buffers and peak GPU memory of each. `--n`, `--layers`, `--branches`, `--runs`, `--device`. C++ only | `matmul`, `to`, `synchronize`, `configure`, `device_stats` |
| `schedule_bench` | the scheduler off and on, like the original library's benchmark: five programs (chain, wide, heads, attention, tree) at n = 64–512, alternating rounds; wall time, GPU time (timestamps), barriers, same result. `--sizes`, `--rounds`, `--iterations`, `--device`, `--markdown <file>`. Vulkan only. C++ only | `matmul`, `gemm`, `to`, `configure`, `synchronize`, `device_stats` |
| `bench` + `bench.py` | ours against PyTorch: the same kernels (`dot`, `matmul`, three `gemm` forms) and programs (`linear_stack`, `attention`, `matrix_power`) on identical inputs, timed the same way (median of synchronized calls), with peak device memory and a checksum. `bench_report.py` tunes every device first, runs both sides and writes [`docs/BENCHMARKS.md`](../docs/BENCHMARKS.md) | `dot`, `matmul`, `gemm`, `to`, `synchronize`, `device_stats` |
| `blas_errors` | `dot`, `matmul` and `gemm` called wrongly, one mistake at a time (shapes, transposes, C, beta, devices, kernel parameters), with the message each one gets. C++ only | none: every call is rejected by the checks |
| `devices` | the devices this machine and build can run on, best first, and the default (`--device` changes it). C++ only: it has no result to compare | none |

`control.py` shows how close PyTorch gets to each step, and says where it has no equivalent: there are no
per-call tiles, and autotuning (TunableOp) is CUDA-only and process-wide. Its results still match, because
the "how" never changes the result.

`relu` and `softmax` are the only operations outside BLAS that the examples use. The library has the rest
of a network too (normalization, losses, convolutions, recurrent cells, attention, optimizers): the README
lists them.

## Running them

```sh
make                                              # builds build/client/<name>

uv run client/compare.py                          # every example, each side on its best device
uv run client/compare.py --device cpu             # both on the CPU
uv run client/compare.py attention --device metal # ours on Metal, PyTorch on mps
```

Each side can also be run alone:

```sh
make run power_iteration ARGS="--device cuda"   # or build/client/power_iteration --device cuda
uv run client/power_iteration.py --device cuda  # or make run power_iteration.py ARGS="..."
```

`uv run` reads `pyproject.toml` in the repository root and creates `.venv/` with PyTorch the first time;
there is nothing to install by hand.

## Comparing on the same hardware

| Ours | PyTorch |
|---|---|
| `cpu` | `cpu` |
| `cuda` | `cuda` |
| `metal` | `mps` |
| `vulkan` | none: compare against our own `cpu` run |

Without `--device`, each side picks its own best device. Ours prefers CUDA, then Metal, then Vulkan, then
the CPU; PyTorch's prefers `cuda`, then `mps`, then `cpu`. On a machine where those differ, pass `--device`.

## How "the same input and output" is guaranteed

- **Inputs:** both languages use the same random number generator (xorshift32 in `common/client.hpp` and
  `common/client.py`). Every value is a float32 that both compute exactly, so the inputs are identical bit
  for bit, as long as each program draws its tensors **in the same order with the same seed**. Scale
  factors are powers of two, so scaling stays exact too.
- **Operations:** each C++ call has a direct PyTorch counterpart:

  | Ours | PyTorch |
  |---|---|
  | `gemm` | `addmm` |
  | `gemv` | `addmv` |
  | `gemm_strided_batched` | `baddbmm` / `bmm` |
  | `nrm2` | `linalg.vector_norm` |
  | `asum` | `abs().sum()` |

  Constants like the attention scale 1/8 and the step size 1/1024 are chosen to be exact in float32.
- **Output:** each program prints one line of JSON, `{"program", "device", "results"}`. `compare.py` matches
  them key by key.
- **Tolerance:** `|ours − torch| ≤ 1e-5 + 1e-4·|torch|`, the same test as `numpy.isclose`. Results can't be
  identical bit for bit: two libraries add the same numbers in a different order (tiling, threads, warp
  reductions), and float addition isn't associative. The tolerance is far tighter than any real bug, which
  shows up as errors of 1e-1 or more.

## Adding an example

1. **Write `<name>.cpp` and `<name>.py`,** drawing tensors in the same order with the same seed. Use seeds
   not yet in use.
2. **Report the same keys from both:**
   - a few individual values (`head`);
   - a total of a larger tensor (`total`);
   - the final scalar of the algorithm.
3. **Avoid outputs that can flip on a rounding difference,** such as `argmax` between two near-equal values.
4. **Check it:** `uv run client/compare.py <name>`.

**Naming in the C++ examples:** types are written without a prefix (`Tensor`, `Device`, `GemmKernel`),
through the `using mf::...` declarations in `common/client.hpp`. Functions keep `mf::` (`mf::gemm`,
`mf::dot`), so every call shows that it goes into the library. Add a `using` there for any new type you
need.

CMake picks up new `.cpp` files on its own.

## The API these examples use

The API is written: [`include/mensurflow.hpp`](../include/mensurflow.hpp) includes one header per group, and
each header comments every function it declares. The examples use these parts:

- **Setup and devices** (`device.hpp`): `init(argc, argv)` reads `--device`, `--autotune` and
  `--tuning-file`; `default_device`, `list_devices`, `best_device`, `cpu()`, `gpu(n)`, `name`; `device_stats`
  counts what the library did on a device on its own (uploads, downloads, allocations, reuses, barriers).
- **Tensors** (`tensor.hpp`): `tensor(values, shape)` and `zeros` on the host, `to(t, device)` (the only
  function that moves values), and the free functions `item(t)` and `to_vector(t)`, which read values back.
- **BLAS** (`blas/*.hpp`): `dot`, `nrm2`, `asum`, `scal`, `matvec`, `gemv`, `ger`, `matmul`, `gemm`,
  `gemm_strided_batched`. The "what" (`GemmParams`: alpha, beta, `trans_a`, `trans_b`) decides the result.
- **Outside BLAS:** `relu` (`elementwise.hpp`) and `softmax` (`reduction.hpp`).

The "how" is always the last argument: a struct per op with the device, `autotune` and only the parameters
its kernel has (`DotKernel`: threads, simd, block, items; `GemmKernel`: threads, simd, tiles). Every other op
takes a `Kernel` (device, autotune, threads and simd on the CPU, block and items on our GPU kernels), and is
tuned under its own name like dot and gemm. 0 or empty means the library decides. A value outside the op's
list, or one its kernels do not have, throws, naming the allowed values.

**Precedence:**
- **Device:** `Device{}` is auto. The call's `.device`, then the default device (`--device`), then the
  tuning file's choice, then the device holding the inputs, then `best_device()`. With kernel parameters
  fixed by hand, auto only picks devices whose kernel has them.
- **Kernel parameters:** set fields, then the tuning file (if the program declared one), then the defaults.

`GemmTiles` exists only on Vulkan: `bm × bn` is a workgroup's tile of C, `bk` the depth step, and `tm × tn`
each thread's tile in registers. The CPU kernel has no tiles (`threads` and `simd` only), and cuBLAS and MPS
choose their own.

Every operation returns a new tensor; nothing is changed in place. Ops never move their inputs: a call on a
GPU with an input on the host is rejected with the fix, so the examples put their data where they run with
`to()` ([`FINAL_PLAN.md`](../docs/FINAL_PLAN.md), 2.1).
