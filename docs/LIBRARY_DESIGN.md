# Library design: how we build an API users like

What experienced library authors agree on, and what each point means for this library. The style of the code
itself is in [`CODE_STYLE.md`](CODE_STYLE.md); the scope and order of work are in
[`FINAL_PLAN.md`](FINAL_PLAN.md).

## 1. Write the user's code first

**Casey Muratori** ("Designing and Evaluating Reusable Components", 2004): write the code that *uses* the API
before writing the API. If the calling code is awkward, the API is wrong, however good the implementation is.

**For us:**
- **Programs first:** before any implementation, `examples/` gets real programs written as if the library
  already existed:
  - an MLP forward pass;
  - power iteration (`gemv` + `nrm2` + `scal`);
  - batched attention (`gemm_strided_batched`);
  - the `a = a + b; print(a)` loop.
- **They are the specification:** the headers exist to make those programs as simple as possible.

## 2. Simple things simple, complex things possible

**Alan Kay:** "Simple things should be simple, complex things should be possible." Muratori calls this
*granularity*: there's a high-level call, the lower layers under it are reachable too, and a user drops down
a layer only where they need to, without rewriting the rest.

| Layer | Example | Who uses it |
|---|---|---|
| High | `matmul(a, b)` | everyone |
| Middle | `gemm(a, b, &c, {.alpha = 2, .trans_b = true})` | users who need BLAS control |
| Low | `gemm(…, {.params = {.bm = 128}})`, `.to(dev)`, explicit streams | users tuning performance |

Each layer is built from the one below it, and the high-level call never removes an option the low-level one
has.

## 3. Deep modules

**John Ousterhout** (*A Philosophy of Software Design*):
- **Deep modules:** a small interface with a lot of functionality behind it. `matmul` is the ideal: one
  function, with tiling, packing, threading, backends and tuning behind it.
- **Pull complexity downwards:** the library deals with a hard problem once, so users don't deal with it
  every time. Automatic data movement ([`FINAL_PLAN.md`](FINAL_PLAN.md), 2.1) is exactly this.
- **Define errors out of existence:** design calls so the error can't happen. `x.to(dev)` on the same device
  isn't an error; it does nothing. `sum` of an empty tensor is 0, not an exception.

## 4. Easy to use correctly, hard to use wrongly

**Joshua Bloch** ("How to Design a Good API and Why it Matters"):
- **"When in doubt, leave it out."** A function can be added later, but almost never removed.
- **Names are the API.** If a function is hard to name, it's usually doing the wrong thing.
- **Fail fast:** a wrong shape is caught at the call, with a message that says what to do, not as a crash
  three kernels later.

**For us:**
- **Checked at the boundary:** shapes are checked in the public function, and errors name the shapes and
  devices involved.
- **Every public function is a promise,** so a function goes into a public header only when an example
  program needs it.

## 5. Don't break the user

**Linus Torvalds:** "We do not break userspace." **Hyrum's law:** with enough users, someone depends on every
observable behaviour, even the ones never promised.

**For us:**
- **A small public surface,** because every behaviour in it becomes something someone depends on.
- **Versioning:** the tuning file and the API are versioned.
- **Tests are written as users:** they include only the public header, never internals. A broken test then
  means a broken user.

## 6. Easy to bring into a project

**Sean Barrett** (the `stb` libraries):
- **Easy to add is the value:** a library is worth only as much as it is easy to add to a project.
- **The user controls resources:** the user can supply the allocator, and nothing starts threads or prints
  output unless asked.

**Rob Pike:** "A little copying is better than a little dependency."

**For us:**
- **The build:** one CMake target with a clean `find_package`.
- **Vendor SDKs are optional:** without CUDA the build still works, just without CUDA.
- **No dependencies** beyond what each backend actually needs.
- **The library prints nothing:** traces and counters appear only on request.

## 7. Clear beats clever

**Rob Pike:** "Clear is better than clever" and "Make the zero value useful." **Brian Kernighan:** debugging is
twice as hard as writing the code, so code written as cleverly as possible is, by definition, too clever to
debug.

**For us:**
- **The style guide is this rule:** [`CODE_STYLE.md`](CODE_STYLE.md) is how we keep the code clear.
- **The zero value is safe:** `Tensor{}` is a valid, safe value. Printing it says "undefined tensor"; it
  doesn't crash.

## 8. Know your data

**Mike Acton** ("Data-Oriented Design and C++"): the purpose of all code is to transform data; if you don't
understand the data, you don't understand the problem. Where there is one, there are many: design for the
common case of many items, not one.

**For us:**
- **The common case:** a user calls the same kernel thousands of times, with the same shapes, in a loop.
- **So the per-call cost matters:** dispatch, allocation and barriers. That is why we have memory pools,
  dependency levels and tuning per shape.
- **Design for the loop:** the API is designed for "the same call many times", not for "one call".

## 9. Hide the work, not the cost

**Muratori:** the most common library mistake is hiding expensive operations behind cheap-looking calls. A
user can't optimize what they can't see.

This and point 3 pull in opposite directions, and both are right. The library **does** the hard work itself
(moving data, choosing tiles, choosing devices), but it **shows** what that work cost:
- **Counters and traces** for every transfer, allocation and barrier.
- **The observability tool** shows them per program.
- **A strict mode** throws instead of moving data, for finding unwanted moves.

Convenient by default, transparent on request: that is the line between "convenient" and "magic".

## 10. Documentation is examples

**Ousterhout and Bloch:** documentation says *what* and *why*, not *how*; the best documentation is short
examples that work.

**For us:**
- **Every public function** has a 1–3 line comment and a usage example.
- **The `examples/` programs from point 1** are built and run in CI, so they can never go stale.

## How the rewrite starts

1. **`examples/`:** the user programs from point 1, written before the library exists.
2. **`include/mensurflow.hpp`:** the smallest header that makes them compile: `Tensor`, the 11 BLAS
   functions, `best_device`, `.to()`.
3. **The CPU backend:** the simplest correct version of all 11, in the style of [`CODE_STYLE.md`](CODE_STYLE.md),
   with tests through the public header only.
4. **CUDA and Metal:** one kernel at a time, following [`FINAL_PLAN.md`](FINAL_PLAN.md), without changing the
   header.
