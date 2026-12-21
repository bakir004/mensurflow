# Plan: GPU Out-of-Memory Handling

## Today

An allocation goes through `MemoryPool::acquire` (`src/backends/vulkan/core/memory.cpp`):

```
Tensor::empty → MemoryPool::acquire
   1. a cached allocation of the right size?  → reuse it
   2. else vkAllocateMemory
        └─ VK_ERROR_OUT_OF_DEVICE_MEMORY → std::bad_alloc
   3. caught: trim the cache (allocations the GPU has finished with), retry once
   4. still no room → std::bad_alloc reaches the user
```

What's missing:

- **The error says nothing.** A bare `std::bad_alloc` names neither the device, the size, nor the cause.
- **Users can't see memory use.** `MemoryPool::Stats` exists internally (live and cached allocations, cached bytes), but there is no public API, no peak and no budget.
- **There is no way to hand cached memory back to the system.** The pool keeps up to 1 GiB, released only on overflow, OOM or exit.
- **The pool reacts only after the driver fails.** On Windows and AMD the driver may not fail at all: it silently moves memory to system RAM, which is 10–30× slower. On Apple silicon the system starts swapping instead.
- **Size limits aren't checked up front.** A tensor beyond `maxStorageBufferRange` or a 32-bit shader index can fail late, or produce wrong results.

Principles:

- **Mechanism in the library, policy with the user.** Report clearly, give tools, avoid trouble. Never swap tensors to the CPU automatically: that hides costs and makes performance unpredictable.
- **Keep two quantities apart:** *live* memory (in tensors) and *reserved* memory (live + cache). The fix depends on which one is the problem.

## Step 1: a clear `OutOfMemory` error

**Goal:** an OOM tells the user what was requested, where it went, and what to do.

```
OutOfMemory: could not allocate 6.00 GiB on vulkan:0
  in use by tensors: 9.40 GiB   cached by the pool: 0 B (already trimmed)
  device budget: 12.00 GiB      device usage: 11.80 GiB (other apps included)
  hint: reduce the batch size, free unused tensors, or call mf::empty_cache()
```

- Add `class OutOfMemory : public std::bad_alloc` to the public headers. It holds `device`, `requested`, `live`, `cached`, `budget` and `usage`, and has a `what()` with the message above. It derives from `bad_alloc`, so existing `catch` blocks still work.
- Keep the current trim-and-retry in `MemoryPool::acquire`; throw `OutOfMemory` only after the retry fails.
- Track `live_bytes` in the pool: add on acquire, subtract on release.
- Emit a `vk::oom` trace event with the same numbers before throwing.

**Tests:**
- A request larger than the heap throws `OutOfMemory`; the message names the device and the size; the exception is catchable as `std::bad_alloc`.
- After the throw, the pool is still usable: a normal allocation succeeds.

**Effort:** small.

## Step 2: memory statistics and `empty_cache()`

**Goal:** users can see and control GPU memory.

```cpp
struct MemoryStats {
    std::size_t live_bytes;     // in tensors right now
    std::size_t cached_bytes;   // freed by tensors, kept by the pool
    std::size_t peak_bytes;     // the highest live_bytes since the last reset
    std::size_t budget_bytes;   // VK_EXT_memory_budget, 0 if unsupported
    std::size_t usage_bytes;    // the process's usage of that heap, 0 if unsupported
    std::size_t allocations;    // VkDeviceMemory objects alive
};

MemoryStats memory_stats(Device device);
void empty_cache(Device device);       // synchronize, then return all cached memory to the driver
void reset_peak_stats(Device device);
```

- **Public API.** Declare it in `include/mensurflow/device.hpp` (or a new `memory.hpp`), route it through the registry to the backend, and implement it for Vulkan. The CPU backend returns zeros; `empty_cache` does nothing.
- **Pool.** Add `peak_bytes` to `MemoryPool::Stats`. `empty_cache` calls `stream.synchronize()`, then `pool.trim(UINT64_MAX)`.
- **Device.** Enable `VK_EXT_memory_budget` when available, and read it with `vkGetPhysicalDeviceMemoryProperties2` + `VkPhysicalDeviceMemoryBudgetPropertiesEXT` for the heap that tensors use.

**Typical use:** run one training step, read `peak_bytes`, and choose the batch size from it.

**Tests:**
- `live_bytes` rises and falls with tensor lifetimes.
- `peak_bytes` keeps the maximum until reset.
- After `empty_cache`, `cached_bytes == 0` and the number of allocations drops.
- The budget is non-zero when the extension is present.

**Effort:** small to medium.

## Step 3: check sizes and limits up front

**Goal:** a tensor that can't work fails at once with a clear error, never with wrong numbers.

- When allocating, check the size against `maxMemoryAllocationSize` (`VK_KHR_maintenance3`, core in 1.1) and the heap size.
- When binding a buffer to a kernel, check the bound range against `maxStorageBufferRange`.
- In kernels, check element counts against what the shader's index type can address (`uint32`). Each kernel either throws or splits the work.
- Use a distinct error message from OOM: "too large for this device's limits" is not "out of memory".

**Tests:**
- Requests just above each limit throw the right error.
- Requests just below the limits succeed (where memory allows).

**Effort:** small.

## Step 4: budget-aware trimming

**Goal:** stay under the driver's budget instead of finding out after the fact.

- Before `vkAllocateMemory`, if `usage + request > budget`:
  1. trim the cache;
  2. if it still doesn't fit, try anyway (some drivers succeed), and throw `OutOfMemory` on failure.
- Optionally add a user cap, `MENSURFLOW_VULKAN_MEMORY_FRACTION` (for example 0.8 of the budget). It is useful when several programs share one GPU.
- Cache the budget reading and refresh it every N allocations or on a trim. The query isn't free, and the value changes slowly.

**Why it matters:** on Windows and AMD it avoids silent migration to system RAM, which shows up only as a 10–30× slowdown. On Apple silicon it avoids pushing the system into swap.

**Tests:**
- With a small fraction cap, allocations beyond it trim first, then throw `OutOfMemory`.
- Without a cap, behaviour is unchanged.

**Effort:** medium.

## Step 5: memory in the observability tool

**Goal:** users can see where the peak happens and what caused it.

- **Trace events.**
  - `vk::allocate` already exists. Add `vk::release`, `vk::trim` and `vk::oom`, each carrying bytes plus the live and cached totals after the event.
  - Add a counter event for live, cached and budget, using the Chrome trace `"ph":"C"` format.
- **Dashboard** (`observability/web/`):
  - a "memory over time" chart under the flame chart, showing live, cached and the budget line;
  - the peak marked with the span that was running at that moment.
- **Program page:** report the peak memory of each demo program.

**Why it matters:** this fits the project's main advantage of explaining performance (see [`ADVANTAGES.md`](ADVANTAGES.md)). PyTorch needs a separate snapshot tool for this.

**Effort:** medium.

## Out of scope

- **Automatic swapping of tensors to the CPU.** It is unpredictable, and it hides the costs the tool should show.
- **Chunking or batching inside the library.** That is the user's policy, since it depends on the algorithm.
- **Retrying a failed op with smaller tiles.** It is complex, and rarely the real problem.
- **Sparse resources and user-managed paging.** Not needed for current workloads.

## Order and milestones

| Step | Effort | Payoff | Milestone |
|---|---|---|---|
| 1. `OutOfMemory` error | small | high | OOM messages are actionable |
| 2. `memory_stats`, `empty_cache`, peak | small to medium | high | Users can size batches |
| 3. Size and limit checks | small | high (prevents wrong results) | No silent failures at large sizes |
| 4. Budget-aware trimming | medium | medium (Windows/AMD) | No silent fallback to slow memory |
| 5. Memory timeline in the dashboard | medium | high for the project | Peak memory is explained, not just reported |

Steps 1–3 together are about a day's work and cover what users actually run into. Steps 4 and 5 can follow independently.

Every step runs the Vulkan tests under validation and synchronization validation, in both the unified and staging memory modes.
