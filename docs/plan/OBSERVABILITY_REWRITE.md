# Observability rewrite

> **Status (2026-12-15): implemented.** See [observability/README.md](../../observability/README.md) for the
> result. It differs from the plan below in four ways:
> - Times are stored as milliseconds (`*_ms` columns), as the runner reports them.
> - `--search grid` is the exhaustive search over each kernel's fixed value lists. The library gained
>   `TuneOptions::on_point` (progress) and `TuneOptions::space_only` / `TunedCall::regions` (the space, for the
>   signature and heatmap). It did not gain a new `SearchMethod`.
> - A new `observe space` command reports a call's tunable space without measuring.
> - The CPU "kernel" number in Benchmarks is `op_ms` (outermost spans), which matches what PyTorch's profiler
>   reports for an aten op.

## Context

Today the dashboard (`observability/`) is one 1,639-line `index.html`, a stdlib `serve.py` with a local SQLite
store, and the C++ runner `observe.cpp`. It works, but:
- results live only on one machine;
- the Kernels table is wide and loose;
- demo programs are hardcoded inside `observe.cpp`;
- nothing compares us with PyTorch.

The team is Aldin, Asja, Bakir, Tarik and Vedad, each on different hardware. They want:
- a shared Neon Postgres database (project `royal-bonus-92142924`, already linked; `.env` has `DATABASE_URL` and
  `DATABASE_URL_UNPOOLED`), so everyone sees everyone's times per kernel × mode × person;
- a new Neon-style UI with three views: **Kernels**, **Programs** and **Benchmarks** (ours vs PyTorch);
- a kernel page that shows a call's signature, separating input parameters from tunable ones, with a
  grid-search autotune UI.

Decisions already made with the user:
- vanilla JS split into ES modules (no build step);
- a person picker in the UI;
- PyTorch measured from Python with `torch.profiler`;
- auto-tuning gets a working UI now, and the user will rework the algorithm later.

## Architecture

```
observability/
  serve.py              HTTP server (stdlib http.server) + job queue + SSE progress; Postgres via psycopg
  observe.cpp           C++ runner (kept; gains --repeat N, grid search, program registry, JSON-lines progress)
  programs/             one file per demo program (C++) + torch/<name>.py twins for benchmarks
  bench/torch_bench.py  PyTorch runner: kernels and programs, prints JSON like observe
  bench/torch_ops.py    our op name -> torch callable + input builder (same shapes/dtype as observe)
  db/migrations/*.sql   schema, applied in order by `serve.py --migrate`
  web/                  index.html, css/neon.css, js/{app,api,state,ui,kernels,kernel_page,programs,benchmarks,charts}.js
  requirements.txt      psycopg[binary], python-dotenv (torch separate: requirements-bench.txt)
```

- **Python environment:** `serve.py` runs from a venv at `observability/.venv`, which is git-ignored, and loads
  `.env` from the repo root.
- **No database:** without `DATABASE_URL` it falls back to the existing SQLite `results/observe.db`, so the
  dashboard still works offline. That fallback is a small `Store` interface with two implementations.
- **One run at a time:** runs go through a single-worker **job queue**, so measurements never overlap and
  disturb each other.
- **Progress:** each job streams progress to the page over Server-Sent Events (`GET /api/jobs/<id>/events`).
  `observe` prints one JSON line per finished cell or tuning point.
- **Reuse:**
  - from `serve.py`: `Runner.call`, `op_docs()` (descriptions from header comments), `tuning_file()` and
    `demo_source()`, which gets generalized to read `programs/<name>.cpp`;
  - from `observe.cpp`: the op table and input builders, `cmd_run` timing, `cmd_call` and `cmd_program`
    tracing, and `cmd_tune`.

## Database schema (`db/migrations/001_init.sql`)

```sql
create table people   (id smallint primary key, name text unique not null);
insert into people values (1,'Aldin'),(2,'Asja'),(3,'Bakir'),(4,'Tarik'),(5,'Vedad');

create table machines (id serial primary key, fingerprint text unique not null,  -- hash of cpu+gpus+os
                       hostname text, os text, cpu text, gpus jsonb, created_at timestamptz default now());

-- mode: cpu_seq | cpu_simd | cpu_threaded | metal | mps_graph | cuda | vulkan | torch_cpu | torch_mps | torch_cuda
create table measurements (
  id bigserial primary key,
  person_id smallint not null references people, machine_id int not null references machines,
  kernel text not null, mode text not null, size_label text not null,   -- small|medium|large|custom
  shape jsonb not null, dtype text not null default 'f32', threads int,
  timing text not null check (timing in ('duration','count')), timing_value double precision not null,
  samples int not null, median_ns double precision not null, mean_ns double precision,
  p10_ns double precision, p90_ns double precision, min_ns double precision, gpu_ns double precision,
  settings jsonb, git_commit text, created_at timestamptz not null default now());
create index on measurements (kernel, mode, size_label, person_id, created_at desc);
create view latest_measurements as
  select distinct on (person_id, machine_id, kernel, mode, size_label) * from measurements
  order by person_id, machine_id, kernel, mode, size_label, created_at desc;

create table program_runs (id bigserial primary key, person_id smallint references people,
  machine_id int references machines, program text, device text, iterations int,
  total_ns double precision, stats jsonb, trace bytea /* gzip Chrome JSON */, created_at timestamptz default now());

create table benchmarks (id bigserial primary key, person_id smallint references people,
  machine_id int references machines, kind text check (kind in ('kernel','program')), name text,
  shape jsonb, ours_mode text, torch_device text, torch_version text,
  ours_kernel_ns double precision, ours_wall_ns double precision,
  torch_kernel_ns double precision, torch_wall_ns double precision, created_at timestamptz default now());

create table tune_runs (id bigserial primary key, person_id smallint references people,
  machine_id int references machines, kernel text, device text, inputs jsonb, axes jsonb,
  points jsonb, best jsonb, default_ns double precision, best_ns double precision,
  created_at timestamptz default now());
create table schema_migrations (version int primary key, applied_at timestamptz default now());
```

- **Migrations:** they use `DATABASE_URL_UNPOOLED`; normal traffic uses the pooled `DATABASE_URL`.
- **One row = one kernel × one mode × one person:**
  - Machine and size distinguish repeated runs.
  - `latest_measurements` is what the tables show.
  - History is every row.

## UI: Neon look and feel (`web/css/neon.css`)

- **Colours:**
  - near-black background `#0c0d0d`, panels `#131415`;
  - 1px borders `#232425`;
  - Neon green `#00e599` for accents and primary buttons;
  - muted text `#8a8f98`.
- **Type and spacing:**
  - Inter or the system sans-serif, with monospace for numbers and signatures;
  - small radii (6px), dense 28–32px rows;
  - no external fonts or scripts.
- **Sidebar, top:** a vertical nav with inline SVG icons: **Kernels**, **Programs**, **Benchmarks**.
- **Sidebar, below the nav:**
  - the current kernel list grouped by blas, elementwise and so on, with the same coloured support dots;
  - each kernel opens its kernel page.
- **Top bar:**
  - the person picker (the 5 names, saved in `localStorage`, overridable by `MENSURFLOW_USER`);
  - a machine badge (CPU/GPU from `observe list`);
  - a DB status dot (Neon connected, or local SQLite);
  - the global run settings:
    - size: small/medium/large;
    - threads;
    - timing: **Duration** (seconds, e.g. 1 s) or **Count** (N runs); the median is reported.
- **Address bar:** hash routing is kept (`#kernels`, `#programs`, `#benchmarks`, `#kernel/<name>`).

## View 1: Kernels

Compact table, one row per kernel, grouped by op group:

| Kernel | CPU | Metal | MPSGraph | CUDA | Vulkan |
|---|---|---|---|---|---|
| ▶ `mat…_packed`  <br> <small>Multiplies two matrices whose last…</small> | seq 1.2 ms ▶<br>SIMD 310 µs ▶<br>thr 48 µs ▶ | 21 µs ▶ | — | n/a | 30 µs ▶ |

- **Kernel column:**
  - the name with a **middle ellipsis** at 20 characters (`first 9 … last 10`), full name in a tooltip;
  - under it, the description with an **end ellipsis** (CSS `text-overflow: ellipsis`).
- **CPU column:** sequential, SIMD and threaded SIMD stacked vertically. Each line has its time and its own ▶.
  The gains (SIMD×, thread×) appear in a tooltip.
- **GPU columns:** Metal, MPSGraph, CUDA and Vulkan.
  - A **column picker** (a checkbox popover, saved in `localStorage`) hides or shows any column.
  - A cell is greyed out when the kernel isn't implemented for that mode, and shows "n/a" when this machine
    lacks the device.
  - MPSGraph has no backend yet, so its column is "—" until one exists.
- **▶ buttons:**
  - one per cell;
  - one per row (every mode of that kernel);
  - one per group header (every kernel × mode in the group);
  - *Run all* plus *Stop* at the top.

  Queued cells show a spinner, and progress arrives over SSE.
- **Whose times a cell shows** (a selector above the table):
  - **Me** (the default; the selected person's latest);
  - **Team best**, with the person and machine named in the cell's tooltip;
  - any one person.

  Every new result is written to the DB under the selected person.
- **Fastest marker:** the fastest mode per row stays marked in green.

## View 2: Programs

- **One file per program** in `observability/programs/<name>.cpp`:

  ```cpp
  MF_PROGRAM(gpu_chain, "C = A B, then E = C D; C never leaves the device") {
      auto a = ...;   // body gets (const ProgramContext& ctx) with ctx.device, ctx.execution, ctx.iterations
  }
  ```

  - `programs/registry.hpp` defines `MF_PROGRAM`, which registers into a static table.
  - `observability/CMakeLists.txt` globs `programs/*.cpp` into `observe`.
  - The existing `mlp` and `gpu_chain` move out of `cmd_program` into files.
  - Adding a program means dropping in one file and rebuilding. `observe list` reports the programs.
- **Source pane:** it shows the whole file, not the `demo:begin/end` markers any more.
- **Page:**
  - a **program dropdown**, plus a device picker, iterations and *Trace*;
  - everything the current page has: the timeline with host lanes and the GPU row, per-op totals, `vk::`
    data-movement stats, hover-to-highlight source lines, *All events* and *Open trace file*.
- **Storage:** every run is saved to `program_runs`, with its gzip trace. A "previous runs" list (team-wide)
  reopens any stored trace.

## View 3: Benchmarks (ours vs PyTorch)

- **Runner:** `bench/torch_bench.py`, from a separate venv with `requirements-bench.txt`. When torch is
  missing, the view says how to install it.
- **Op table:** `bench/torch_ops.py` maps each comparable op to a torch callable, e.g.:
  - `matmul` → `torch.mm`
  - `add` → `torch.add`
  - `softmax` → `torch.softmax`
  - `sum` → `torch.sum`
  - ...

  It also builds the same shapes and dtype (f32) that `observe` uses.
- **Fairness rules,** focused on the kernel:
  - Inputs are created and moved to the device **before** timing. Both sides use the same shapes and the same
    thread count (`torch.set_num_threads` = `OMP_NUM_THREADS`).
  - Both sides use the same warm-up and the same Duration/Count timing setting, and report the median.
  - **Kernel time** (the headline number):
    - **torch:** `torch.profiler` self device time for CUDA/MPS kernels, and the aten op's self CPU time on
      CPU. This excludes the Python interpreter and the dispatcher above the aten op.
    - **ours:** the `kernel` span from the trace (CPU and Metal), or the `gpu:` timestamps on Vulkan.
  - **Wall time per call** (secondary): a synchronized loop on both sides (`torch.cuda/mps.synchronize`; we
    read the result), so the user sees the per-call overhead too.
- **Kernel benchmarks:** a table of op | shape | ours | torch | ratio, with a horizontal bar per row. Rows can
  be filtered by device pair (cpu↔torch_cpu, metal↔torch_mps, cuda↔torch_cuda, vulkan↔torch_mps).
- **Program benchmarks:**
  - Each `programs/<name>.cpp` can have a twin `programs/torch/<name>.py` that does the same work.
  - Both time only the program body, after setup, synchronized at the end, as the median over N iterations.
- **Storage:** results go to `benchmarks` and are shown team-wide.

## Kernel page (`#kernel/<name>`)

- **Signature line,** in monospace:

  `matmul(` <span>A: f32[m=1024, k=512], B: f32[k=512, n=1024]</span> `;` <span>tile_m=64, tile_n=64, tile_k=16</span> `)`

  - Input parameters (set by the user's program) are shown in **blue**.
  - Tunable parameters (settings that can be set by hand or auto-tuned) are shown in **green**, with a legend.
  - Hovering a tunable parameter shows its default and its allowed values.
  - The data comes from `observe list`, extended with each kernel's input-parameter names and tunable axes per
    device.
- **Times:** a team table of person × mode, read from `latest_measurements`. Below it, a history chart per mode
  over time, from `measurements`.
- **Autotune:** a systematic **grid search** over fixed value lists per kernel and device.
  - The lists are declared next to the kernel's `TunableKernel` settings, which is where validity is checked
    today: `src/core/dispatcher.hpp`, the CPU gemm (`src/backends/cpu/ops/gemm/gemm_packed.hpp`) and Metal
    (`src/backends/metal/gemm.mm`).
  - Example for a tile axis: `16, 32, 48, 64, 96, 128, 160, 192, …, 1024` (step 32 after 96, not just powers
    of two). Points the kernel rejects (threadgroup or shared-memory limits) are skipped and shown as invalid.
  - `observe tune --search grid` is added to `SearchMethod` (beside `BinarySampling` and `Exhaustive` in
    `include/mensurflow/tuning.hpp`). It streams one JSON line per point.
  - The view shows:
    - a progress bar (points done / total, ETA);
    - for two axes, a live heatmap of time per (axis1, axis2), with the other axes at their best; for more,
      one strip chart per axis;
    - the current best against the default.

  Results go to `tune_runs` and to the existing `results/tuning.txt`. The user will rework the algorithm later,
  so only the UI and the grid are built now.

## Extra ideas (included, small)

- **Regression flag:** a cell turns amber when the latest time is more than 10% slower than the person's
  previous run on the same machine.
- **Correctness column** in the run results: max |ours − CPU reference| for GPU modes, red above tolerance.
- **git commit + dirty flag** stored with every measurement, shown in tooltips, so slowdowns can be traced to
  commits.
- **Copy as Markdown** on every table, for reports and the weekly task.

## Implementation order

1. **Plan doc:** write `docs/plan/OBSERVABILITY_REWRITE.md` and add the README link.
2. **DB layer:**
   - `requirements.txt`;
   - the migration;
   - `serve.py --migrate`;
   - the `Store` interface (Postgres + SQLite fallback);
   - machine fingerprint;
   - person and settings API.
3. **Runner changes in `observe.cpp`:**
   - the `--repeat N` (Count) timing mode;
   - JSON-lines progress;
   - `list` reports modes, tunable axes, input-parameter names and programs.
4. **Job queue + SSE** in `serve.py`.
5. **Web shell:** `web/`, `neon.css`, the sidebar nav, the top bar, routing.
6. **Kernels view:** the compact table, ellipses, the column picker, the ▶ cell/row/group buttons, the
   person selector.
7. **Programs:** the `programs/` folder + registry, move the 2 demos, the dropdown, the timeline port.
8. **Kernel page:** the signature, team times, history; the grid search plus progress/heatmap UI.
9. **Benchmarks:** `torch_ops.py`, `torch_bench.py`, the program twins, the view.
10. **Remove** the old `index.html` and update `observability/README.md`.

## Verification

- `python3 observability/serve.py --migrate` creates the tables. Check them with
  `psql "$DATABASE_URL_UNPOOLED" -c '\dt'` and confirm the 5 people rows.
- `cmake --build build --target observe observe_scalar`, then `ctest --test-dir build` (58/58 still pass).
- In the browser, at http://localhost:8765:
  - pick a person;
  - ▶ one cell, then one row, then one group;
  - check new `measurements` rows have the right person, mode and timing;
  - switch the timing setting to Count and to Duration;
  - hide and show columns, then reload and check the setting persisted.
- **Persistence check:** stop the server and restart it. The table should reload from the DB. Selecting another
  person should show their times (seed one row for "Asja" with SQL to check).
- **Programs:**
  - add a trivial `programs/hello.cpp` and rebuild; it should appear in the dropdown;
  - trace `gpu_chain` on `vulkan:0` and check the GPU row and stats as before.
- **Benchmarks:**
  - install `requirements-bench.txt`;
  - run matmul cpu↔torch_cpu and metal↔torch_mps; check both kernel and wall times appear;
  - sanity check: torch's kernel time is ≤ its wall time.
- **Kernel page:** matmul shows the blue/green signature, and a grid tune on `metal:0` streams progress, draws
  the heatmap and stores a `tune_runs` row.
- **Offline fallback:** with `.env` hidden, the dashboard starts on SQLite.
