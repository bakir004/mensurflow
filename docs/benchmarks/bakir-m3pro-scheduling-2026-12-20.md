# Dependency scheduling on Vulkan: serial barriers vs dependency levels (M3 Pro, MoltenVK)

Bakir, 2026-12-20. Code: `main` at `800b51d` plus the uncommitted scheduler change (see
[docs/plan/SCHEDULING.md](../plan/SCHEDULING.md)). Machine: MacBook Pro, Apple M3 Pro, `vulkan:0`
through MoltenVK (unified memory). Raw output: `raw/bakir-scheduling-2026-12-20/run{1,2}.{txt,csv}`.

```
cmake --build build --target scheduling_benchmark
./build/scheduling_benchmark --device vulkan:0 --sizes 64,128,256,512 --iters 30 --rounds 5 --csv out.csv
```

## What is measured

Five programs (`benchmarks/scheduling_benchmark.cpp`), all n × n float32 matmuls or GEMMs:

| Program | Work per iteration | Commands | Levels |
|---|---|---|---|
| `chain` | `x = x W`, 8 times | 8 | 8 (no parallelism: the control) |
| `wide` | `y_i = x W_i`, 8 of them | 8 | 1 |
| `heads` | `h_i = x W_i`, `y_i = h_i V_i`, 4 heads, written head by head | 8 | 2 |
| `attention` | `Q, K, V = x Wq, x Wk, x Wv`; `S = Q Kᵀ`; `O = S V`; `out = O Wo + x` | 6 | 4 |
| `tree` | 8 products `A_i B_i`, joined in pairs by `L_a W + L_b` | 15 | 4 |

- **Two schedules,** switched at run time with `set_gpu_schedule`, in the same process:
  - **serial:** a barrier before every command, the older stream;
  - **levels:** a barrier only between dependency levels.
- **Rounds:** the two schedules alternate, 5 rounds of 30 iterations each, so clocks, pipelines
  and memory are the same for both.
- **One iteration** records the program and waits for it: one batch, one submit.

Each row reports:

| Column | Meaning |
|---|---|
| **wall** | median host time per iteration (recording, submit and the wait) |
| **GPU** | median GPU span of the batch, from the first command's start timestamp to the last one's end |
| **overlap** | the summed GPU time of the commands divided by that span |
| barriers per iteration | serial / levels; each count includes the barrier at the batch start |

Every row also checked that both schedules give bit-identical results; all did.

## Results (run 1; run 2 agrees within a few percent, see the raw files)

Times in µs. Speedup = serial ÷ levels; above 1.00× means levels was faster.

| Program | n | wall serial | wall levels | wall speedup | GPU serial | GPU levels | GPU speedup | barriers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| chain | 64 | 441 | 435 | 1.01× | 315 | 325 | 0.97× | 8 / 8 |
| chain | 128 | 387 | 394 | 0.98× | 258 | 256 | 1.00× | 8 / 8 |
| chain | 256 | 617 | 618 | 1.00× | 395 | 396 | 1.00× | 8 / 8 |
| chain | 512 | 1875 | 1877 | 1.00× | 1580 | 1582 | 1.00× | 8 / 8 |
| wide | 64 | 344 | 304 | **1.13×** | 272 | 167 | **1.63×** | 8 / 1 |
| wide | 128 | 424 | 398 | 1.06× | 277 | 236 | 1.17× | 8 / 1 |
| wide | 256 | 643 | 611 | 1.05× | 419 | 445 | 0.94× | 8 / 1 |
| wide | 512 | 1891 | 1859 | 1.02× | 1606 | 1627 | 0.99× | 8 / 1 |
| heads | 64 | 338 | 326 | 1.04× | 278 | 169 | **1.65×** | 8 / 2 |
| heads | 128 | 424 | 400 | 1.06× | 272 | 214 | 1.27× | 8 / 2 |
| heads | 256 | 640 | 617 | 1.04× | 414 | 417 | 0.99× | 8 / 2 |
| heads | 512 | 1896 | 1882 | 1.01× | 1609 | 1619 | 0.99× | 8 / 2 |
| attention | 64 | 304 | 298 | 1.02× | 207 | 165 | 1.25× | 6 / 4 |
| attention | 128 | 361 | 358 | 1.01× | 209 | 165 | 1.27× | 6 / 4 |
| attention | 256 | 522 | 511 | 1.02× | 306 | 303 | 1.01× | 6 / 4 |
| attention | 512 | 1495 | 1487 | 1.01× | 1208 | 1203 | 1.00× | 6 / 4 |
| tree | 64 | 492 | 451 | 1.09× | 531 | 362 | **1.47×** | 15 / 4 |
| tree | 128 | 657 | 628 | 1.05× | 533 | 381 | **1.40×** | 15 / 4 |
| tree | 256 | 1160 | 1124 | 1.03× | 841 | 820 | 1.03× | 15 / 4 |
| tree | 512 | 3436 | 3393 | 1.01× | 3109 | 3083 | 1.01× | 15 / 4 |

## What it shows

1. **The control holds.** `chain` has no parallelism, so both schedules record the same 8
   barriers. It comes out at 1.00× (±3%) at every size, so the setup is sound.
2. **Small kernels get faster on the GPU, by 1.2–1.65×.** The faster cases are the ones where
   the levels removed barriers and each matmul is small (n = 64 or 128).
   - The GPU time saved is roughly proportional to the barriers removed: about 15–20 µs each.
     For n = 64:

     | Program | GPU µs saved | Barriers removed |
     |---|---:|---:|
     | wide | 105 | 7 |
     | heads | 109 | 6 |
     | tree | 169 | 11 |
     | attention | 42 | 2 |

   - Host wall time improves less, 1.02–1.13×, because recording, submitting and waiting cost
     about 150–250 µs per iteration no matter the schedule.
3. **The win here is not concurrency.** Overlap stays below 1.0 under both schedules (0.75–0.99;
   see the raw files), so no two kernels ran at the same time. MoltenVK runs a command buffer's
   dispatches one after another. What the levels remove is the cost of each barrier itself:
   draining the GPU and the gap before the next dispatch starts. That cost is fixed, so it
   matters for small kernels and disappears for large ones.
4. **Large kernels: no change.** At n = 256–512 every program is within ±1–3%, apart from one
   outlier, `wide` at 256 (GPU 0.94× in both runs, while its wall time is 1.05× *faster*).
   - One possibility: a single matmul of that size already fills the GPU, and running 8 of them
     back to back without barriers changes cache behaviour.
   - Another: MoltenVK places the timestamps differently when there is no barrier between them.

   It's open, and small.

## What this does not answer

Whether independent kernels **overlap** on a GPU whose driver runs them concurrently. Native
Vulkan on NVIDIA and AMD does: independent dispatches without a barrier between them may run
together. That is where the levels should show overlap above 1.0× and bigger wins, for kernels
too small to fill the GPU.

**To do: Asja (RTX 3060), Vedad (RX 5700).**
- Run the command above on `vulkan:0` and add your report next to this one.
- Also run once with synchronization validation on, for correctness.
- The columns to compare are **overlap** and **GPU speedup** for `wide`, `heads` and `tree` at
  n = 64 and 128.
