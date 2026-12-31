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
| `attention` | softmax(Q·Kᵀ/√d)·V over 4 heads | `gemm_strided_batched`, plus `softmax` |
| `control` | the low layer: one call on every device, forced tiles, an invalid tile, a tuned call, work kept on the CPU, the counters | `gemm`, `dot`, `nrm2` |
| `devices` | the devices this machine and build can run on, best first, and the default (`--device` changes it). C++ only: it has no result to compare | none |

`control.py` shows how close PyTorch gets to each step, and says where it has no equivalent: there are no
per-call tiles, and autotuning (TunableOp) is CUDA-only and process-wide. Its results still match, because
the "how" never changes the result.

`relu` and `softmax` are the only operations outside the 11 BLAS kernels. They are needed for any real
network.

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

## The API these examples assume

This is the specification for `include/mensurflow.hpp`. The header gains each part when its folder in `src/`
is written; today it has only the tensor functions (`src/tensor/`):

```cpp
namespace mensurflow {
// Setup and devices
void        init(int argc, char** argv);          // reads --device and --mf-autotune
Device      default_device();                     // from --device, else the best available
std::string name(Device);                         // "cpu", "cuda:0", "metal:0", "vulkan:0"

// Tensors
Tensor tensor(std::vector<float> data, Shape shape);   // on the host; moves to a device when used there
Tensor zeros(Shape shape);
float  Tensor::item() const;                           // a 0-d tensor's value, brought to the host
std::vector<float> to_vector(const Tensor&);           // every value, brought to the host

std::vector<Device> list_devices();
Device best_device();                             // cuda, then metal, then vulkan, then cpu
Device cpu();  Device cuda(int index);  Device metal(int index);  Device vulkan(int index);

// "What": user parameters, which decide the result.
struct GemvParams { float alpha = 1, beta = 0; bool trans = false; };
struct GemmParams { float alpha = 1, beta = 0; bool trans_a = false, trans_b = false; };

// "How": kernel parameters, which decide only the speed. 0 or empty means "the library decides":
// the tuning file first, then the kernel's defaults. Values outside the kernel's list throw, naming the
// allowed values.
struct Kernel       { Device device = {}; bool autotune = false; };
struct VectorKernel { Device device = {}; bool autotune = false; int block = 0, items = 0; };  // levels 1-2
struct GemmTiles    { int bm = 0, bn = 0, bk = 0, tm = 0, tn = 0, threads = 0; };
struct GemmKernel   { Device device = {}; bool autotune = false; GemmTiles tiles = {}; };     // level 3

// BLAS (the 11 kernels of the final plan). The "how" is always the last argument.
Tensor dot(const Tensor& x, const Tensor& y, VectorKernel = {});     // 0-d results stay on the device
Tensor nrm2(const Tensor& x, VectorKernel = {});
Tensor asum(const Tensor& x, VectorKernel = {});
Tensor scal(float alpha, const Tensor& x, VectorKernel = {});
Tensor copy(const Tensor& x, VectorKernel = {});
Tensor matvec(const Tensor& a, const Tensor& x, VectorKernel = {});
Tensor gemv(const Tensor& a, const Tensor& x, const Tensor* y = nullptr, GemvParams = {}, VectorKernel = {});
Tensor ger(float alpha, const Tensor& x, const Tensor& y, const Tensor* a = nullptr, VectorKernel = {});
Tensor matmul(const Tensor& a, const Tensor& b, GemmKernel = {});
Tensor gemm(const Tensor& a, const Tensor& b, const Tensor* c = nullptr, GemmParams = {}, GemmKernel = {});  // c may be [n]
Tensor gemm_strided_batched(const Tensor& a, const Tensor& b, const Tensor* c = nullptr, GemmParams = {},
                            GemmKernel = {});

// Outside BLAS, needed by the examples
Tensor relu(const Tensor& x, Kernel = {});
Tensor softmax(const Tensor& x, int axis, Kernel = {});

// What the library did on its own
struct Stats { int64_t uploads, readbacks, allocations, barriers; };
Stats stats();
}
```

**Precedence:**
- **Device:** `kernel.device`, then the tuning file's choice, then the device holding the inputs, then
  `best_device()`.
- **Kernel parameters:** set fields, then the tuning file, then the defaults.

`GemmTiles` means the same thing on every backend:
- **GPU:** `bm × bn` is a workgroup's tile of C, `bk` the depth step, and `tm × tn` each thread's tile in
  registers.
- **CPU:** they are the packed GEMM's `mc × nc`, `kc` and the micro-kernel's `mr × nr`.

Every operation returns a new tensor; nothing is changed in place. Inputs are moved to the device the
operation runs on automatically, once ([`FINAL_PLAN.md`](../docs/FINAL_PLAN.md), 2.1).
