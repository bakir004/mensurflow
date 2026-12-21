# MensurFlow matmul experiments

The experiment log and committed results are the shared record of the original benchmark and optimization chats. Start from the matching section and check the tested revision before applying a finding to current code.

| Investigation | Repository evidence and practical use |
|---|---|
| Initial AVX2/FMA work, square products, and OpenBLAS comparison | `docs/MATMUL_OPTIMIZATION.md` §§1–13. Use the scalar/correctness checks and packing and kernel benchmarks to distinguish packing cost from the microkernel ceiling. On supported x86 hosts, measure local peak with `fma_peak_benchmark` when reporting percent of peak. |
| Strided inputs and thread strategy | §§14–22. Test transposed, sliced, and padded inputs and preserve packed-path correctness at tails. Compare thread placement and work splits on the actual topology. Consult §19 before repeating abandoned experiments. |
| Network shape mix and BLAS regressions | §§23–29. Inspect dimensions individually, especially one-row and narrow outputs. Read §§27–28 for MKL/AOCL comparisons and the shapes where AOCL led. Use §29 to choose realistic large products. |
| Portable kernels and tuning | §§30–32, `docs/AUTOTUNING.md`, `docs/plan/MATMUL_PORTING.md`, and `docs/benchmarks/bakir-m3pro-2026-12-02.md`. Use local baseline measurements and the autotuner for team and blocking parameters. Check the M3 Pro baseline for NEON and Accelerate behavior. |
| Pool spin, idle gaps, and output reuse | §§33–34. The 5900X thread breakdown at 2048 showed about 2–5% waiting despite profiler attribution to the barrier. Controlled idle gaps showed a benefit from 50 ms spin versus 2 ms. On Windows, the cache helped fresh large outputs when the blocks fit in it. |
| Training step | `docs/benchmarks/asja-ryzen9-5900x-2026-12-05-train-step.md`. The measured gains primarily came from buffer reuse. PyTorch still led across the measured workloads, and the FFN results were variable. Use an operation-level profile when isolated GEMM and training-step results disagree. |

## Runnable presets

Build the requested target(s) in Release using the repo's `docs/BENCHMARKING.md` setup. OpenBLAS is needed for the shape benchmark target; MKL and AOCL-BLIS load at runtime when available. Use a CPU PyTorch environment for the training reference. From the source root:

```text
python benchmarks/run_matmul.py focus --bin-dir <release-bin> --out <new-log-dir> --threads 12,24
python benchmarks/run_matmul.py standard --bin-dir <release-bin> --out <new-log-dir> --runs 3
python benchmarks/run_matmul.py large --bin-dir <release-bin> --out <new-log-dir> --runs 3
python benchmarks/run_matmul.py training --bin-dir <release-bin> --out <new-log-dir> --runs 1
```

Use the interpreter that imports PyTorch to launch the training preset. Run from the checkout corresponding to the binaries so the recorded revision describes the intended build. The runner uses the host's shape-benchmark thread defaults for `standard` unless threads are supplied. The other presets use 12 and 24 by default, matching the Ryzen experiment. Pass `--threads` for the target host.

| Preset | Historical parameters |
|---|---|
| `focus` | `shape=2048,2048,2048`, defaults to one internal round for triage. Use `--rounds 3` for a full comparison. |
| `standard` | 25 shapes at 1, 12, and 24 threads on the 5900X. Three launches at three rounds per launch, `api=1`, revision `d419b7d`. Pass `--threads 1,12,24` to match the recorded run. |
| `large` | Six explicit triples in the runner, 12 and 24 threads, three launches at three rounds per launch, `api=1`, revision `f262f52`. |
| `training` | C++ benchmark followed by CPU PyTorch once per thread count. 30 steps per round and three rounds. The C++ harness tries the four spin/cache combinations. Historical MensurFlow revision `f13a858`. |

The December 5 shape harness reported one warm-up call, a 300 ms settle, and the median of seven timing samples (three for slow calls). The published tables take the median across external runs as well. Read the raw headers for the active settings on a new host. At the historical settings a launch took roughly nine minutes for either shape suite and 74 seconds for the complete training comparison. The archived results are in `docs/benchmarks/asja-ryzen9-5900x-2026-12-05-{shapes,large-shapes,train-step}.md`.

## Focused follow-ups

- For the 2048³ thread breakdown, the historical command used `gemm_thread_benchmark sizes=2048 threads=12,24 parallel=4,5 pool=1 pin=1 rounds=7`. Compare pinned and unpinned with equivalent strategy and spin settings.
- To separate spin and allocation effects, the historical API probe used `pool_spin_benchmark m=512 n=3072 k=768 spin=2000,50000 gap=1,20 rounds=5 iters=30`. For a cache-only check, alternate new processes with `MENSURFLOW_CPU_CACHE_MB=0` and the variable unset, keeping spin and gaps fixed.
- For tuning a different architecture or cache topology, follow the tuner commands in `docs/plan/MATMUL_PORTING.md`. Compare the specific regressing shapes and the broad shape suite before proposing a new default.
