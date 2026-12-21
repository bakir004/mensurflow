# Plan: Online Autotuning

## Status (2026-12-20): framework in place

The boundaries are implemented. The search itself and GPU timing are deliberately minimal, to be
replaced:

| Piece | Where | State |
|---|---|---|
| Switch | `mensurflow::init(argc, argv)` takes `--mf-autotune[=off\|use\|tune]` and `--mf-tuning-file=PATH` out of `argv`; `MENSURFLOW_AUTOTUNE` / `MENSURFLOW_TUNING_FILE` without `init`; `configure_autotune()` from code | done |
| Modes | `use` (default: apply the file), `tune` (apply, and search what is missing), `off` | done |
| Hook | `dispatch()` asks `OnlineTuner::before()` for a tunable kernel's settings, runs the call, and hands its time to `after()`. No wrapper, no `Algorithm` | done |
| Per-kernel grid | Each kernel's fixed `TunableKernel::space` (the axes and their values), filtered by `allowed` | done (existing declarations) |
| Size classes | Key values rounded up to 1, 2, 3, 4, 6, 8, 12, ... (2^k and 1.5·2^k); the CPU adds the exact thread count | done |
| Search | `detail::StepSearch` (`next()` / `report(point, ms)`), chosen in `make_step_search`. The one strategy so far, `GridStepSearch`, measures the default first, then every allowed point | **replace / extend** |
| Measuring | Synchronize, time the host span, synchronize; `warmup` untimed calls and `samples` timed calls per candidate; median | **replace on GPUs** with deferred timestamp timing (section 4) |
| File | `mensurflow_online_tuning.txt`, tab-separated, one line per (machine, kernel, version, device, size class); other machines' lines kept; written to a temporary file and renamed; saved at exit in `tune` mode | done (no lock yet, section 7) |
| Progress | `autotune_stats()`: calls, applied, candidates, timed, searches started/finished, results loaded, candidates measured/planned | done |
| Tests | `tests/core/online_tuning_test.cpp`: size classes, the grid search on a synthetic function, the flags, a tune → save → reload → use cycle on a real kernel | done |
| Example | `examples/online_autotune.cpp` | done |

On the M3 Pro, the CPU matmul searches of the example (3 layer shapes) finish in the second epoch.
The Metal and Vulkan grids have about 1,400 candidates for the same three shapes, at 4 calls each,
so a plain grid needs hundreds of epochs there. That is the motivation for the search to come.
Unfinished searches are not saved; they start again on the next run.

## Idea

The user writes their program normally, with no wrappers, and runs it with autotuning switched on:

```
MENSURFLOW_AUTOTUNE=1 ./my_program      # tunes while it runs, saves results to a local file
./my_program                            # later runs read the file and use the tuned settings
```

- **What gets tuned.** While tuning is on, the library tunes every tunable kernel call it sees, at the shapes the program actually uses, and saves the results to a local file.
- **Refining over time.** Running the program again, several times or for as long as the user likes, refines the results.
- **Long, repetitive programs.** These can simply leave tuning on. Once every shape the program uses has been tuned, nothing more is tuned, and the remaining cost is one lookup per call.

This is the pattern PyTorch ships as **TunableOp**:

- `PYTORCH_TUNABLEOP_ENABLED=1` turns it on;
- GEMM shapes seen during a run are tuned and written to a CSV file;
- later runs read the file.

### Compared with the current design

Today the user wraps the algorithm in `mf::Algorithm`, calls `tuner.tune(algorithm, inputs)`, and runs it with `run(inputs, tuner)` (see [`docs/AUTOTUNING.md`](../AUTOTUNING.md)).

| | `Algorithm` + `tune()` (today) | Online (this plan) |
|---|---|---|
| User code changes | Wrap the algorithm, call `tune()` and `run(inputs, tuner)` | None |
| Calls that benefit | Only those inside the wrapper | Every call in the program |
| Shapes covered | The inputs passed to `tune()` | Whatever the program actually runs |
| Whole-run check (discard if slower) | Yes | No (per-call results) |

`Algorithm` + `tune()` can stay as an optional advanced mode for its whole-run check.

## Design

### 1. Switching it on

- `MENSURFLOW_AUTOTUNE=1` turns it on. The library can't see the user's `argv`, so the switch is an environment variable rather than a command-line flag.
- `mf::set_autotune(bool)` does the same from code, for users who want their own `--autotune` flag.
- `MENSURFLOW_AUTOTUNE=0` forces the default settings and ignores the file, e.g. for reproducible experiments.
- Without either, the file is read if it exists, and nothing is tuned.

### 2. Amortized search: one candidate per real call

Each real call of a not-yet-tuned key runs **the next candidate** of that key's search, is timed, and its output is the real output. Search state (points measured, samples, best so far) is saved in the file, so the search continues across runs.

Why not tune everything on the first sight of a shape (a burst)?

- **In-place ops break.** A burst runs every candidate on the real inputs. In-place ops such as an SGD update, or gemm with β ≠ 0 accumulating into C, would apply their effect once per candidate unless they wrote to scratch outputs.
- **Scratch outputs cost memory**, and can cause an out-of-memory error near the limit.
- **The first call pauses for a long time.**

The amortized search has none of these problems:

- each call runs exactly once;
- no extra memory is needed;
- the cost per call is small;
- the search converges naturally.

Required change:

- **Step-by-step search.** `detail::search` (`src/core/tuning.cpp`) currently drives the objective in a loop. It must work in steps instead: "give me the next point to try" and "here is its time". Binary sampling and exhaustive search both fit this form.
- **Unchanged:** the search space (`space(args)`, `allowed(args, config)`), early stop (`give_up`) and confirmation stay as they are.

### 3. Correctness guard

Every configuration is a correct kernel; the tests check all configurations against the CPU reference. As a guard:

- On a candidate's first use, also run the default configuration, into a scratch output, and compare with the current tolerance (1e-3 of the largest magnitude).
- On a mismatch, use the default's output, blacklist the candidate in the file, and log it.
- After that first check, candidates run alone.

The first-use check is the only place a scratch output is needed, and only once per candidate. For in-place ops, run the check on copies of the inputs, or skip it and rely on the tests.

### 4. Measuring one call

- **CPU:** wall time around the call.
- **GPU:** the GPU timestamps (`gpu:<shader>` spans from `vk::Stream`). They give each dispatch's real duration without flushing or waiting, so batching stays intact and the program's flow isn't distorted. Without them, every tuned call would need a synchronize.
  - Results arrive when the batch finishes, so the search step is recorded at that point, not at the call.
  - Timestamps must be enabled while tuning, even if no trace collector is listening.
- **Noise:**
  - keep several samples per candidate and use the median;
  - finish each key with a confirmation round that re-times the top few candidates and the default.

  Results get better across runs instead of being decided by one noisy sample.
- **GPU warm-up:** a cold GPU runs at low clock. Don't record samples during the first ~1 s of GPU work in each run.

### 5. `Execution::Auto` device choice

- **Which calls.** Kernel settings are tuned for every tunable call, including explicit `Execution::GPU` / `Execution::CPU` calls. The *device* is tuned only for `Execution::Auto` calls.
- **Input location is part of the key.** "matmul 512×512×512 with inputs on the CPU" and "the same with inputs on `vulkan:0`" are different entries.
- **Transfers count.** A GPU try from CPU inputs is timed including the transfer to the GPU.
- **Choices cascade.** Choosing the GPU for one op puts the next op's inputs on the GPU, so the next op is tried under a different key. Greedy per-call choices usually end up right (once data is on the GPU, the GPU wins easily), but they aren't guaranteed to be optimal. That's accepted.

### 6. Keys and changing shapes

- **Key:** (kernel, device, dtype, input location for `Auto`, shape class).
- **Shape class** rounds each dimension up to the next power of two. This keeps the file small when shapes vary: the last, smaller batch of an epoch, variable sequence lengths, data-dependent sizes. Similar shapes share results.
- **Budget:** `MENSURFLOW_AUTOTUNE_BUDGET` (e.g. `60s`) bounds the total tuning overhead per run. Past it, new keys use the defaults. This makes leaving tuning on always safe, including for programs with time limits (games, RL environments).

### 7. The file

- **Location:** `~/.cache/mensurflow/tuning.txt` by default; `MENSURFLOW_TUNING_FILE` overrides it.
- **Machine identity.** Results are keyed by device name, driver version and library version. A new GPU, a driver update or a changed kernel never reuses stale results; mismatched entries are ignored and kept.
- **Writes are incremental and atomic.** Save after each finished key (and periodically for search state), by writing a temp file and renaming it. Ctrl-C, a crash, or "run until I stop it" never lose or corrupt results.
- **Several processes** (two runs, data-loader workers) may write at once. Lock the file around the write, or merge: re-read, combine, write.
- **Format:** extend the current text format with a state per entry (`searching` with its points and samples, `done` with the best setting, `blacklist`).

### 8. Smaller cases

- **Threads:** tuning is serialized per key, so two threads don't search the same key at once. Other keys and untuned calls are unaffected.
- **Reproducibility:** tuned and untuned runs can differ in the last bits of floating point, because different tile orders sum differently. This is documented; `MENSURFLOW_AUTOTUNE=0` forces the defaults.
- **Tuning off with an unknown key:** the call uses the defaults. At exit, a one-line hint is printed once, e.g. "12 shapes ran untuned; run with MENSURFLOW_AUTOTUNE=1".
- **Observability:** each tuning step is emitted as a trace event (key, candidate, time), so the dashboard can show the search progressing during a real run.

## Steps

| Step | What | Done when |
|---|---|---|
| 1 | Step-by-step search: refactor `detail::search` into next-point / report-time form | `tests/core/tuning_test.cpp` finds the known minimum of the synthetic function in step mode with both methods |
| 2 | Keys, shape classes, and file format with entry states, machine identity, atomic writes and locking | Round-trip tests; a killed process leaves a valid file; two concurrent writers lose nothing |
| 3 | Online tuning of kernel settings on the CPU (wall time) behind `MENSURFLOW_AUTOTUNE` / `set_autotune` | A CPU matmul loop converges to the same setting as `tune()`, across several runs |
| 4 | GPU timing from timestamps, warm-up skip, and the budget | A Vulkan matmul loop converges with no extra submits or waits; the budget caps overhead |
| 5 | Correctness guard with blacklisting | A deliberately wrong candidate is blacklisted, and the output stays correct |
| 6 | `Execution::Auto` device tuning with input location in the key | An MLP with `Auto` ops ends up on the GPU when the GPU is faster, with no hand-placed `Execution::GPU` |
| 7 | Exit hint, trace events, docs (`docs/AUTOTUNING.md`, README) | The dashboard shows a search progressing during a run |

Steps 1–3 give a working, user-visible feature on the CPU. Steps 4–6 bring the GPU in. They fit the GPU MLP milestone, since new Vulkan kernels become tunable just by declaring their search space.

## Out of scope

- **Joint tuning of several calls**, e.g. tile choices that interact through the cache. Per-call results are accepted.
- **Globally optimal device placement.** Greedy per-call choices are accepted.
- **Sharing tuning files between machines.** Files are per machine by design.
