# Code style: Odin-style C++

The goal is code that one person can read top to bottom and fully understand. We write C++ as "C with a few
conveniences", close to how Odin programs are written: plain data, plain procedures, explicit control flow.
C++ allows all of this; it just doesn't force it, so we keep to these rules ourselves.

All code on the `rewrite` branch follows this guide. The rewrite starts from an empty tree and brings
functionality back one slice at a time (BLAS first, see [`FINAL_PLAN.md`](FINAL_PLAN.md)). The original
code stays on `main` for reading and comparing; nothing is copied over without being reworked to these
rules. How the public API is designed is in [`LIBRARY_DESIGN.md`](LIBRARY_DESIGN.md).

## Rules

### 1. Data is plain structs, behaviour is free functions

```cpp
struct Tensor {
    Storage* storage;
    i64      offset;
    Shape    shape;
    Strides  strides;
    DType    dtype;
};

i64    numel(const Tensor& t);
Tensor transpose(const Tensor& t, int d0, int d1);
```

- **No hiding:** no `private`, no `friend`, no `get_x()`/`set_x()`. If a field shouldn't be touched, a comment
  says so.
- **Methods:** only where they make the PyTorch-like public API read better (`t.shape()`, `t.to(dev)`), and
  then they just forward to a free function.

### 2. `switch` instead of virtual inheritance

We have four fixed backends, known at compile time, so a `switch` on the device type is the dispatch:

```cpp
Tensor dot(const Tensor& a, const Tensor& b) {
    Tensor out = alloc({}, a.dtype, a.device);
    switch (a.device.type) {
    case CPU:    cpu_dot(a, b, out);    break;
    case CUDA:   cuda_dot(a, b, out);   break;
    case Metal:  metal_dot(a, b, out);  break;
    case Vulkan: vulkan_dot(a, b, out); break;
    }
    return out;
}
```

- **Grep finds everything:** `cuda_` finds every CUDA path.
- **One hop:** a call goes from the op to the backend function, with no registry, no `std::function`
  table and no `OpId`.
- **Tagged unions:** a value that differs per backend (a buffer handle, a stream) is a struct with a
  `DeviceType` tag and a `union` or `void*` handle, not a class hierarchy.

### 3. Each op has its own parameters

```cpp
struct GemmParams { float alpha = 1, beta = 0; bool trans_a = false, trans_b = false; };
Tensor gemm(const Tensor& a, const Tensor& b, const Tensor* c = nullptr, GemmParams p = {});

gemm(a, b, nullptr, {.trans_b = true});   // designated initializers, Odin-like
```

No shared "every op's arguments" struct: `OpArgs` with 25 fields, of which each op uses 2, is what this
replaces.

### 4. Errors as values inside, exceptions only at the edge

- **Inside:** backends and kernels return an `Error` enum marked `[[nodiscard]]`, and use `TRY(expr)` (our
  `or_return`) to pass it up.
- **At the edge:** only the public API turns an error into an exception, because that is what PyTorch-like
  users expect.

### 5. `defer`, and RAII only for owned resources

- **`defer`:** a `defer { … };` macro (a scope guard) for one-off cleanup.
- **RAII:** only for types that really own something: a GPU buffer, a Vulkan handle, a file. Forgetting a
  `vkDestroy*` is a leak nobody sees, so those get destructors.
- **No `shared_ptr`** unless something is genuinely shared with an unknown lifetime. Tensor storage is the
  main case.

### 6. Explicit allocators

- **Who allocates:** memory comes from an allocator you can name, through a parameter or a `thread_local`
  context, as Odin's `context.allocator` does.
- **Temporaries:** a step's temporary tensors can use an arena that is reset at the end of the step.

### 7. Templates only where the compiler needs the type

- **Dtype:** a `switch (dtype)` in one place, instead of templates threaded through every layer.
- **Kernel loops:** templates stay in the innermost loops, where the type or tile size must be a
  compile-time constant for SIMD.

### 8. Folders are packages

- **Folders:** `backends/cpu/`, `backends/cuda/`, `backends/metal/` and `backends/vulkan/` each have one header that lists every procedure they
  expose.
- **Namespaces:** no `detail` namespace tricks and no access structs. If something is internal, it isn't
  in that header.

## Size limits

- **Functions:** at most ~150 lines. A function that does several strategies in sequence becomes one named
  procedure per strategy, plus a `switch` that picks one.
- **Files:** at most ~1,000 lines. A larger file is usually several modules.
- **Variants:** delete the ones that lose. The autotuner chooses parameters (block sizes, thread counts),
  not between several implementations of the same thing. Variants are explored during development; the
  ones that lose on every team machine are deleted, and their measurements move to `docs/benchmarks/`. Git
  keeps the code.

## What we keep from C++

- RAII for resources that are owned (rule 5).
- Exceptions in the public API (rule 4).
- `std::vector`, `std::string`, `std::span` and `std::array`. These are Odin's `[dynamic]`, `string`,
  slices and fixed arrays. Standard containers are fine; hiding behaviour behind abstractions is what we
  avoid.
- Operator overloading on `Tensor` (`a + b`), because it is what PyTorch users expect.

## Comments

- **The why, with measurements:** "n = 256: 266 GFLOP/s on 12 threads, 185 on 24" is worth keeping.
- **Not the what:** don't comment what the code already says.
