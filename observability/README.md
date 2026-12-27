# Observability

A dashboard for mensurflow's kernels, shared by the team (Aldin, Asja, Bakir, Tarik, Vedad):
- run any kernel every way it is implemented;
- trace demo programs;
- race both against PyTorch;
- auto-tune the kernels that have settings.

Every result goes to the team's Neon Postgres database under the person who ran it and the machine it ran on, so
everyone sees everyone's times. The library itself only has the tracing macro; everything else is in this folder.

## Run it

```sh
cmake -S . -B build -DMENSURFLOW_ENABLE_TRACING=ON      # add -DOpenMP_ROOT=/opt/homebrew/opt/libomp on macOS
cmake --build build --target observe observe_scalar

python3 -m venv observability/.venv
observability/.venv/bin/pip install -r observability/requirements.txt         # the database driver
observability/.venv/bin/pip install -r observability/requirements-bench.txt   # optional: PyTorch, for Benchmarks
observability/.venv/bin/python observability/serve.py --migrate                # once: create or update the tables
observability/.venv/bin/python observability/serve.py                          # http://localhost:8765
```

- **Database connection:** `serve.py` reads `DATABASE_URL` (pooled) and `DATABASE_URL_UNPOOLED` (direct, used by
  `--migrate`) from the repository's `.env`, which `neon init` writes. `.env` is git-ignored: ask a teammate for
  it, or run `neon init` with the project id.
- **Without a database:** with no `.env`, no `psycopg`, or `--local`, results go to `results/local.db` on this
  computer only. The pill at the top right says which store is in use.
- **Your name:** choose yourself in the top bar once; the browser remembers it. `MENSURFLOW_USER=Asja` preselects
  it. Every run is saved under that name.

## Files

| file | what it does |
|---|---|
| `observe.cpp` | the C++ runner: a table of every public op with input builders; `list`, `run`, `call`, `program`, `space`, `tune`; prints JSON |
| `programs/*.cpp` | demo programs, one per file, registered with `MF_PROGRAM` (`programs/registry.hpp`); `programs/torch/<name>.py` is the PyTorch version of the same program |
| `bench/torch_bench.py`, `bench/torch_ops.py` | the PyTorch runner and the table that maps each of our ops to its torch call with the same shapes |
| `serve.py` | HTTP server (standard library): the job queue, Server-Sent Events, the API |
| `store.py` | the database: Neon Postgres, or the local SQLite fallback, with the same methods |
| `db/migrations/*.sql` | the schema, applied in order by `serve.py --migrate` |
| `web/` | the page: `index.html`, `css/neon.css`, and one ES module per view in `js/` (no build step, no external scripts) |
| `trace_collector.hpp` | header-only collector: sets the trace hook, stores events, writes Chrome trace JSON |
| `CMakeLists.txt` | the `MENSURFLOW_ENABLE_TRACING` option, `observe`, and `observe_scalar` (linked to a copy of the library built without auto-vectorization) |

## The pages

### Top bar

The top bar holds everything shared by all pages:
- **You:** who you are.
- **Size:** small, medium or large. For example, matmul runs at N = 64, 256 or 1024, and elementwise ops at 16K,
  1M or 16M elements.
- **Threads:** `OMP_NUM_THREADS`; empty means all.
- **Timing:**
  - **Duration:** as many calls as fit in that many seconds.
  - **Count:** exactly that many calls.

  Either way the median is reported.
- **Database pill:** which store is in use.

The sidebar lists every kernel by group. A dot means an implementation exists on this machine:
- blue: CPU
- orange: Metal shaders
- pink: MPSGraph
- green: CUDA
- red: Vulkan

### Kernels

There is one compact row per kernel:
- **Kernel:** the name (shortened in the middle past 20 characters; hover for the full signature and comment) with
  its description under it.
- **CPU:** three lines:
  - *seq*: one thread, built without auto-vectorization (`observe_scalar`);
  - *SIMD*: one thread;
  - *thr*: threaded SIMD.
- **Metal, MPSGraph, CUDA, Vulkan:**
  - A metal:0 result goes under MPSGraph for the ops the Metal backend runs through MPSGraph (dot, add, sub, mul,
    div), and under Metal for our own shaders.
  - **Columns** hides or shows any column.
  - "—" means not implemented; "n/a" means this machine has no such device.

Every cell, every row (all ways of one kernel), every group and *Run all* has a ▶ button. Runs go through a
single queue (see below), and cells show a spinner until their result arrives.

**Showing** picks whose times are shown: your latest, the team's best (with the person named), or any one person.

Colours and marks:
- **green:** the fastest way to run the kernel;
- **amber:** more than 10% slower than the same person's previous run on the same machine;
- **✕:** the GPU result differs from the CPU's (each GPU run is checked against the CPU on the same inputs).

**Copy as Markdown** copies the table as you see it.

### Kernel page (`#kernel/<name>`)

- **Signature:** the call as `name(inputs ; tunable settings)`.
  - The **blue** parameters are the user's: tensor shapes, scalars, and the call's key, for example `m=256 n=256
    k=256`. Tuning results are stored per key.
  - The **green** parameters are the kernel's settings: tile sizes, team size and so on, with their defaults. They
    can be set by hand or found by the auto-tuner. Hover one to see the values the tuner tries.
  - *Tunable on* switches between devices.
- **Times:** each person's latest time per way of running the kernel at the current size. Hover a time for the
  machine, the commit and the spread.
- **History:** every run over time, yours or everyone's, one colour per way of running it.
- **Auto-tune:**
  - **Grid** measures every allowed point of the kernel's fixed value lists. Each tunable kernel declares the
    values per setting, for example Metal tiles `8, 16, 32, 48, 64, 96, 128` (not only powers of two). *Binary
    sampling* is the faster coordinate search.
  - Every point is first checked against the default's result, then timed.
  - The page shows:
    - progress with an estimate of the time left;
    - the default and best times and the speed-up;
    - a **heatmap** of any two settings of a variant: each cell is the best time over the variant's other
      settings;
    - every measured point in order.
  - When the search ends, the tuner times the chosen point again next to the default (confirmation rounds), and
    that result is what is stored. The stored tune goes to the database and to `results/tuning.txt`, the file
    the library reads.
  - **Stored tunes** lists everyone's tunes of the kernel; click one to show it.

### Programs

- Pick a program from the dropdown, a device and iterations, then **Trace**.
- The page shows:
  - the timeline, with one lane per thread plus a GPU lane of the device's own timestamps on Vulkan;
  - stats: wall time, time per iteration, kernel calls, bytes moved each way, dispatches per submit, host waiting
    on the GPU, GPU busy, **GPU overlap** (the commands' GPU time over each batch's span: above 1.0× they ran
    together), the result against the CPU, the program's data moves (explicit `Tensor::to` moves, implicit
    moves, bytes), its tensor memory (allocations, reused from the pool, new driver allocations, peak MiB;
    `memory_stats`) and any `ctx.metric(...)` the program reports;
  - **Memory**: every tensor as a live interval, the fewest buffers per size group (interval colouring), one
    arena layout and the peak alive (`plan_memory`, docs/plan/MEMORY_REUSE.md);
  - time by span;
  - every event;
  - the program's source. Hover a line to light up its spans, or a span to light up its line.
- **Runs** lists everyone's stored runs of the program (with the trace); click one to reopen it.
- **Open trace file** loads any file written by `TraceCollector::write()`; Perfetto and chrome://tracing open the
  same files.

**Adding a program.** Drop a file in `programs/` and rebuild `observe` (the folder is globbed, so cmake picks it
up):

```cpp
#include "registry.hpp"
using namespace mensurflow;

MF_PROGRAM(two_layer, "x W1, relu, W2") {               // MF_PROGRAM_ON(id, "...", "vulkan") prefers a device
    Tensor x = observe::random_tensor({256, 512}, 1, ctx.device);   // setup: not timed, not traced
    Tensor w1 = observe::random_tensor({512, 512}, 2, ctx.device);
    Tensor w2 = observe::random_tensor({512, 10}, 3, ctx.device);
    ctx.begin();                                        // the trace and the clock start here
    for (int i = 0; i < ctx.iterations; ++i) {
        observe::wait_for(matmul(relu(matmul(x, w1, ctx.execution), ctx.execution), w2, ctx.execution));
    }
    ctx.end();                                          // ... and stop here
    // ctx.check(max_abs_error, max_abs_value, elements) reports a result check, if the program has one
    // ctx.metric("barriers saved", n) adds a stat card
}
```

The inputs must be on the device the program runs on (or moved with `.to(ctx.device)`): ops never move
data by themselves (`include/mensurflow/transfer.hpp`). `programs/explicit_branches.cpp` shows explicit
moves and the GPU scheduler: four independent heads that the Vulkan stream records in two dependency
levels, one barrier instead of seven (`docs/plan/SCHEDULING.md`). Run it with
`MENSURFLOW_VULKAN_SCHEDULE=serial` in the server's environment to compare against a barrier per command.

To race it against PyTorch, add `programs/torch/two_layer.py` with
`def run(device, iterations, begin, end)` doing the same work. See `programs/torch/mlp.py`.

### Benchmarks (ours against PyTorch)

Pick a device pair: cpu:0 against torch cpu, metal:0 against mps, vulkan:0 against mps or cuda, and cuda:0
against cuda. Each kernel row and each program with a PyTorch twin has a ▶.

Both sides get the same machine, input shapes (f32), thread count (the Threads setting, or every hardware thread
on both), warm-up and timing setting. Inputs are on the device before anything is timed. Two numbers are reported
per side:

| | ours | PyTorch |
|---|---|---|
| **kernel** (the headline) | the library's own spans. CPU: entering the op to returning (outermost spans; tracing builds). Vulkan: the GPU timestamps. Metal: the `kernel` span. | CPU: the profiler's time of the outermost `aten::` op per call (dispatcher entry to return; no Python or binding). MPS/CUDA: device events around back-to-back calls, divided by the calls. |
| **wall** | one synchronized call: the op plus reading one element | one synchronized call from Python: the op plus `synchronize()` |

Programs report time per iteration of the whole body between `begin()` and `end()`, untraced, with the device
synchronized at both ends.

## Runs, jobs and timing

Every measurement is a job in one queue served by one worker thread, so two measurements never share the machine.
The page follows each job over Server-Sent Events (`GET /api/jobs/<id>/events`). *Stop* cancels what is queued
and ends the running process. The sidebar footer shows what is running.

Timing works as follows:
- **Before timing:** each size gets one warm-up call.
- **Timed calls:** back to back, either for the Duration (as many as fit, at least one) or for the Count. Each
  timed call reads one element of its result, which waits for a GPU to finish. The median is stored, along with
  the mean, p10, p90 and minimum.
- **After timing,** with tracing compiled in, 10 more calls run with the trace hook attached. They give:
  - `kernel_ms`: the median of the `kernel` spans;
  - `gpu_ms`: the median of the GPU timestamps, on Vulkan;
  - `op_ms`: the median of the outermost spans.

  The hook never runs during timed calls.

## The database

Tables (`db/migrations/001_init.sql`):
- **`people`:** the five names.
- **`machines`:** a hash of CPU, GPUs, OS and hostname, plus those fields.
- **`measurements`:** one row per kernel, mode, person, machine, size and run. It holds:
  - the times (ms per call) and sample count;
  - the timing setting and threads;
  - the check against the CPU;
  - the git commit, and whether the tree was modified.
- **`program_runs`:** with the gzip trace.
- **`benchmarks`:** ours against PyTorch.
- **`tune_runs`:** the full tune report.

The view `latest_measurements` is the newest row per person, machine, kernel, mode and size, which is what the
tables show. History reads every row.

To look at the data directly:

```sh
set -a; . ./.env; set +a
psql "$DATABASE_URL" -c "select p.name, kernel, mode, size_label, median_ms, created_at
                         from latest_measurements l join people p on p.id = l.person_id order by kernel, mode"
```

To change the schema, add `db/migrations/002_<what>.sql` and run `serve.py --migrate`. Applied versions are
recorded in `schema_migrations`.

## What is in the library

- **Tracing macros.** `include/mensurflow/trace.hpp` has the `MENSURFLOW_TRACE(...)` macro and a hook pointer.
  With `MENSURFLOW_ENABLE_TRACING` defined, the macro opens a span that ends with the enclosing scope and passes
  one event to the hook: op name, device, dtype, shapes, start and end. Without it, the macro expands to nothing.
- **Where the spans are:**
  - `detail::dispatch()` has one span named after the op and one named `kernel` around the backend kernel;
  - `Tensor::empty`, `to`, `copy_to_host`, `from_host`, `copy_from` and `contiguous` have their own spans;
  - the Vulkan backend has `vk::` spans for data movement, and its GPU timestamps arrive as `gpu:` spans on a
    lane of their own.
- **Tuning hooks.** `TuneOptions::on_point` reports each measured point (the dashboard's live progress), and
  `TuneOptions::space_only` reports each call's search space (`TunedCall::regions`) without measuring (the
  signature and the heatmap axes).

### Tracing your own program

```cpp
#include "trace_collector.hpp"            // add observability/ to the include path
observe::TraceCollector trace;            // starts collecting
// ... mensurflow calls ...
trace.write("run.trace.json");           // open it on the Programs page
```

Inside the library, a span is one macro. Two more annotate it, and all three compile to nothing without
`-DMENSURFLOW_ENABLE_TRACING=ON`:

```cpp
MENSURFLOW_TRACE("vk::upload", device);     // a span from here to the end of the scope
MENSURFLOW_TRACE_BYTES(bytes);              // data this step moved (the "bytes" column)
MENSURFLOW_TRACE_DETAIL("staging copy recorded into batch " + std::to_string(n));  // "what happened"
```
