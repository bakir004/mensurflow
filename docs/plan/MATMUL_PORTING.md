# Tuning the CPU matmul on your own machine

The packed matmul (`src/backends/cpu/ops/gemm/`) was tuned on one machine, Asja's Ryzen 9 5900X
(12 cores, two chiplets). It is 2.1x OpenBLAS there on 25 network-shaped products. Every other CPU
of the team runs its settings unmeasured, and two kernels have never run at all:

- the 8 x 12 NEON kernel on ARM (Bakir's M3 Pro);
- the 12 x 32 AVX-512 kernel (no one has AVX-512).

See `docs/MATMUL_OPTIMIZATION.md`, section 30.

This file has one prompt per person. Paste yours into Claude Code at the root of the repository,
on an up-to-date `main`. The rules below are part of every prompt. They are what keeps each tuning
from making the matmul slower on someone else's machine.

## Rules (all prompts)

1. **Branch.** Work on a branch named `perf/<name>-<cpu>`, for example `perf/bakir-m3pro`. Make it
   from the latest `main`. Never commit to `main`. Open a pull request when done.
2. **Keep the 5900X unchanged.** Do not change any existing number or default. If your CPU needs a
   different value, add it behind a condition that is false on the 5900X. The 5900X has:
   - 12 physical cores and 24 threads, in two L3 domains of 6 cores;
   - 512 KB L2 per core and 32 MB L3 per domain;
   - AVX2 + FMA, no AVX-512.

   Example conditions: ARM only (`MENSURFLOW_GEMM_NEON` or `__aarch64__`); an L2 below 512 KB; a
   single L3 domain; fewer than 8 physical cores. Put CPU-specific block sizes in their own `if`
   block in `initial_blocking()`, after the existing defaults.

   A `constexpr` limit (`min_macs_per_thread`, `smt_max_depth`, ...) that must differ needs two
   steps. First turn it into a value filled once at start-up, with the current number as the
   default. Then override it under your condition. Every override gets a comment naming your result
   file and the measurement.
3. **Correctness first.** Before and after every change, all tests must pass:
   `ctest --test-dir <build> -C Release` (at least `gemm_packed_test`, `gemm_pack_test`,
   `affinity_test` and `thread_pool_test`).
4. **Benchmark rules.** Each one has changed a result by 20% or more on this project.
   - Plugged in, high-performance power mode, other programs closed, the laptop cooled down
     between long runs.
   - Compare variants in the same session, alternating them: old, new, old, new.
   - Report the median and the best of the runs. Treat differences under about 5% as noise.
   - On x86, run `fma_peak_benchmark` first and state results as a percentage of that measured
     peak, not the data-sheet one.
5. **Write down results, not only code.**
   - Write a result file `docs/benchmarks/<name>-<cpu>-<date>.md`, following `TEMPLATE.md`. It
     holds the machine details, the exact commands, the raw tables, and what you changed with
     before/after numbers.
   - Do not edit `docs/MATMUL_OPTIMIZATION.md`. Asja merges the findings there, which avoids
     conflicts between branches.
6. **Read before measuring.** Start from `docs/MATMUL_OPTIMIZATION.md` sections 16-30 and
   "Open items", and `docs/BENCHMARKING.md`. Block sizes, tile shapes and prefetch were already
   swept on the 5900X; do not repeat what is written there, only check whether it holds on your CPU.
7. **The pull request must say:** the CPU, the build (compiler, OS), the baseline against OpenBLAS,
   each change with its A/B numbers, and the command that reproduces the A/B. Asja reruns that
   command on the 5900X before merging. A change that makes the 5900X slower is not merged.

## Running it overnight

**Before you leave it running:**

- **Antivirus.** Turn off Avast (or another antivirus) shields with "until the computer restarts".
  Its file scanning slows the builds and makes the timings noisy, and the shutdown at the end
  turns it back on. Leave Windows Defender on, but add the repository folder as an exclusion.
- **Sleep.** Plug the laptop in and set sleep to "never" while plugged in. If the lid will be
  closed, set closing the lid to "do nothing". A sleeping machine stops the job, and Claude
  cannot wake it. On the Mac, run `caffeinate -dims` in a second terminal.
- **Updates.** Pause Windows Update for a day. An update restart in the night kills the run.
- **Other programs.** Close the browser, games, chat apps and sync clients (OneDrive, Dropbox).
- **Permissions.** Claude Code stops and waits whenever it asks for a permission, so an
  unanswered prompt at 1 a.m. wastes the night. Before leaving, approve the build, test, benchmark
  and git commands it will run ("always allow"), or start it in a mode that does not ask for
  those.
- **Backup shutdown.** If Claude runs out of usage or gets stuck, it cannot shut the machine down.
  Schedule a shutdown yourself, for example 7 hours later:
  - Windows: `shutdown /s /t 25200` (cancel with `shutdown /a`);
  - Linux: `sudo shutdown -h +420`;
  - Mac: `sudo shutdown -h +420`.

**Add this to the end of your prompt:**

```text
This runs unattended overnight. Do not ask me anything; where a choice is needed, take the
safer option and write down why. Save your work as you go: commit to the perf/ branch after
each finished step. When everything is done (or if you cannot continue), write the result file,
commit, push the branch (git push -u origin <branch>; never main), and then shut the computer
down as the very last command:
  Windows: shutdown /s /t 60
  Linux:   systemctl poweroff
  macOS:   osascript -e 'tell application "System Events" to shut down'
```

The macOS command needs no password. `sudo shutdown` would wait for one that nobody types.

## Bakir: Apple M3 Pro (ARM, NEON). Most important

The NEON kernel has only been checked by CI. This is the first real run.

```text
You are working on the mensurflow repository (C++ ML library). Read docs/plan/MATMUL_PORTING.md
("Rules") and follow every rule there. My machine: Apple M3 Pro (5 performance + 6 efficiency
cores, no SMT), macOS. Read docs/MATMUL_OPTIMIZATION.md section 30 first: since commit 0c066dc
the packed GEMM driver builds on 64-bit ARM with an 8x12 NEON kernel
(src/backends/cpu/ops/gemm/gemm_kernel_neon.hpp) that has never been timed.

1. Create branch perf/bakir-m3pro from the latest main. Build Release with Metal off
   (-DMENSURFLOW_METAL=OFF is fine for this work) and with OpenBLAS for the benchmarks
   (brew install openblas; -DOPENBLAS_ROOT=$(brew --prefix openblas)). Run all tests. If any
   matmul test fails, stop and fix that first (it is the first real run of the NEON kernel); show
   me the failure.
2. Baseline. Run gemm_shapes_openblas_benchmark with threads=1,5,11 rounds=3. Also build the
   commit before 0c066dc (git worktree, separate build folder) and run the same benchmark there:
   that is the old plain-loop matmul. Report old vs new vs OpenBLAS per shape.
3. Add Apple Accelerate as a reference library in benchmarks/blas/reference_blas.hpp (dlopen
   /System/Library/Frameworks/Accelerate.framework/Accelerate, cblas_sgemm; a load_accelerate
   like load_mkl, option accelerate=0/1 in the shapes benchmark). Accelerate uses the AMX units,
   so expect it to be far ahead; we need the number anyway.
4. Tune, one thing at a time, each as an alternated A/B with the shapes benchmark:
   a. block sizes: kc= mc= nc= options (KC 256-1024, MC 120-480);
   b. threads: 5 (performance cores only) vs 11; if 11 is slower than 5 on large products, the
      efficiency cores are holding the team back -> try a split that gives them less work
      (static_items / work stealing in gemm_parallel), gated by MENSURFLOW_GEMM_NEON;
   c. NEON packers for A (8-row panels) and B (12-column panels) in gemm_pack.hpp under
      #if defined(__aarch64__) (today they are the scalar reference); check with gemm_pack_test
      and gemm_pack_benchmark;
   d. only if time remains: a NEON version of the one-row path (m == 1) and of narrow outputs
      (n < 16), which on ARM currently go through the packed kernel.
   Every change must be ARM-only (the rules: x86 must compile to exactly the same code).
5. Write docs/benchmarks/bakir-m3pro-<date>.md with all tables and open a pull request with the
   results and the reproduce commands.
```

## Vedad: Ryzen 5 5500 (Zen 3, 6 cores, one L3)

The same AVX2 kernel and settings as the 5900X, but one chiplet and half the cores. Settings that
were tuned for two chiplets and 12 cores may be wrong here.

```text
You are working on the mensurflow repository (C++ ML library). Read docs/plan/MATMUL_PORTING.md
("Rules") and follow every rule there. My machine: AMD Ryzen 5 5500 (Zen 3, 6 cores / 12 threads,
512 KB L2 per core, one 16 MB L3, AVX2, no AVX-512). It runs the same 6x16 AVX2 kernel and the
same defaults as the Ryzen 9 5900X they were tuned on (12 cores, two L3 domains); see
docs/MATMUL_OPTIMIZATION.md, especially sections 16-28 and "Open items".

1. Create branch perf/vedad-ryzen5-5500 from the latest main. Build Release with OpenBLAS
   (-DOPENBLAS_ROOT=..., see docs/BENCHMARKING.md; MKL and AOCL-BLIS optional, same doc). Run all
   tests.
2. Run fma_peak_benchmark (per-core and whole-chip peak). Then the baselines:
   gemm_shapes_openblas_benchmark threads=1,6,12 rounds=3 and matmul_openblas_benchmark (square
   sizes). Report our GFLOP/s as % of the measured peak, and our / OpenBLAS per shape.
3. Check the settings that depend on core count and chiplets, each as an alternated A/B:
   a. block sizes (kc= mc= nc= tiles=); the 5900X chose MC 240, KC 768, NC from the L3;
   b. SMT: 6 vs 12 threads on large and on short-depth products (the smt_* limits in
      gemm_packed.cpp were set on 12 cores);
   c. the small-product thread limits (min_macs_per_thread, min_macs_to_pin, the "half the B
      panels" rule) on small shapes (shape=128,128,128, shape=64,512,784, ...);
   d. private_b / static / finerows / indep options on the shapes where we are weakest here.
4. Any change that helps must be gated so it cannot apply on the 5900X, for example "a single L3
   domain and at most 8 physical cores". Aldin's Ryzen 5 6600H is the same class (6 cores, one
   L3): note in the pull request which of your findings he should confirm on his machine.
5. Write docs/benchmarks/vedad-ryzen5-5500-<date>.md and open a pull request with the results and
   the reproduce commands.
```

## Aldin: i5-6300U (2 cores, 256 KB L2) and Ryzen 5 6600H on Linux

Two things nobody has measured: the small-L2 defaults (BLIS's Haswell values, chosen for CPUs with
less than 512 KB of L2), and any timing on Linux.

```text
You are working on the mensurflow repository (C++ ML library). Read docs/plan/MATMUL_PORTING.md
("Rules") and follow every rule there. I have two machines:
- Intel Core i5-6300U (Skylake, 2 cores / 4 threads, 256 KB L2, 3 MB L3, AVX2), Windows, GCC;
- AMD Ryzen 5 6600H (Zen 3+, 6 cores / 12 threads, 512 KB L2, one 16 MB L3), Ubuntu.
The matmul was tuned on a Ryzen 9 5900X (12 cores, two L3 domains); see
docs/MATMUL_OPTIMIZATION.md, sections 16-28 and "Open items". On CPUs with less than 512 KB L2,
initial_blocking() in src/backends/cpu/ops/gemm/gemm_packed.cpp uses BLIS's Haswell block sizes
(MC 168, KC 256, NC 4080, 4 tiles per thread), which nobody has ever measured.

1. Create branch perf/aldin-i5-6300u-6600h from the latest main. On each machine build Release
   with OpenBLAS (see docs/BENCHMARKING.md; on Ubuntu: sudo apt install libopenblas-dev, then
   -DOPENBLAS_ROOT=/usr if CMake does not find it). Run all tests on both.
2. On both: fma_peak_benchmark, then gemm_shapes_openblas_benchmark (i5: threads=1,2,4; 6600H:
   threads=1,6,12) and matmul_openblas_benchmark. On the i5, let the laptop cool down between
   runs; a 15 W chip throttles (docs/BENCHMARKING.md).
3. i5-6300U (small L2), each as an alternated A/B:
   a. sweep kc= mc= nc= tiles= with the shapes benchmark and gemm_tune_benchmark; the question is
      whether the Haswell values or something else is best with a 256 KB L2;
   b. 2 vs 4 threads (SMT) on large and short-depth products;
   c. the thread limits for small products (min_macs_per_thread etc.), which were set on 12 cores.
   Gate every change on "L2 below 512 KB" (and, if it is about thread counts, on few cores), so
   the 5900X cannot be affected. Asja's i7-10510U (256 KB L2, 4 cores) is in the same class and
   can confirm.
4. Ryzen 5 6600H on Linux: these are the first Linux timings. Check that pinning works
   (gemm_thread_benchmark, pin= option) and repeat step 3 b-c. It is the same class as Vedad's
   Ryzen 5 5500 (6 cores, one L3): compare with his pull request if it exists.
5. Write docs/benchmarks/aldin-i5-6300u-<date>.md and aldin-ryzen5-6600h-<date>.md and open a pull
   request with the results and the reproduce commands.
```

## For Asja: checking a pull request

1. Fetch the branch, build it in its own folder, and run the full tests.
2. Run the A/B from the pull request on the 5900X: the shapes benchmark at 1 and 12 threads, the
   main build and the branch alternated twice.
3. Merge only if new / old stays within noise on every shape (section 30 has the 0.97-1.04 band
   seen when nothing changes).
4. Move the findings into `docs/MATMUL_OPTIMIZATION.md`.
