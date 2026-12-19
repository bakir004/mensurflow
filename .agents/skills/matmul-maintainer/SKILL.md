---
name: matmul-maintainer
description: Investigate, benchmark, tune, or review MensurFlow CPU matmul and GEMM changes. Use for performance regressions, packed kernels, stride handling, thread placement, tensor API overhead, BLAS comparisons, and PyTorch training-step comparisons.
---

# Maintain MensurFlow CPU matmul

## Establish the comparison

1. Identify the requested workload, revision, and timing boundary. Compare the packed kernel with other kernels using reused output buffers. Measure the tensor API separately with `api=1` to include output allocation and dispatch. Use the training-step harness when the question concerns forward, backward, and SGD together.
2. Record the baseline and candidate commits, along with any local changes included in a build. Use separate Release builds with the same compiler, dependencies, flags, and machine settings. Establish the baseline locally when comparing changes on a different CPU.
3. Run the relevant correctness tests before interpreting timings. Cover odd dimensions, row and column tails, and the stride or layout changed by the patch. See `tests/ops/matmul_test.cpp`, `gemm_packed_test.cpp`, `gemm_pack_test.cpp`, and `gemm_batched_test.cpp` under the same directory.

## Choose a measurement

| Question | Entry point |
|---|---|
| Is a particular shape or thread count slower? | `gemm_shapes_openblas_benchmark` with a focused `shape=` or `only=` selection. Capture matched thread counts before comparing each library at its best tested count. |
| Is the time in packing, compute, or the thread pool? | Start with `gemm_pack_benchmark`, `gemm_kernel_benchmark`, or `gemm_thread_benchmark`. Reproduce the loss in the broader harness after isolating it. |
| Is the difference sensitive to idle time or fresh output buffers? | Use `pool_spin_benchmark` and the tensor API. Match gaps and output lifetimes. Check pool spin and buffer cache settings independently. |
| Which parameters work on this CPU? | Read `docs/AUTOTUNING.md` and `docs/plan/MATMUL_PORTING.md`. Tune on the target machine and compare against its defaults on representative shapes. |
| Does the change help a training step? | Run `train_step_benchmark` and `benchmarks/reference/train_step.py` at matching thread counts, steps, and rounds. |

Use `docs/BENCHMARKING.md` for dependency setup and `docs/MATMUL_OPTIMIZATION.md` for prior experiments. Check benchmark argument handling in the checkout under test because available flags and defaults can change.

- Read [the experiment guide](references/experiments.md) for historical results, diagnostic commands, and the December 5 presets.
- Use `benchmarks/run_matmul.py` from the repo root to repeat a preset and capture the commands, revision, wall time, and raw output. Give each revision its own output directory. For alternating A/B comparisons, invoke one run at a time in the desired order.
- For batched products or noncontiguous operands, include `gemm_batched_benchmark` or `gemm_stride_benchmark` before generalizing results from contiguous GEMM.

## Run and report

Keep timed runs sequential on a shared machine. Compare the same shapes, data types, thread counts, warmups, samples, and rounds across revisions. Alternate baseline and candidate when practical. Retain raw output and record CPU, OS, compiler, library versions, commands, timing units, and run-to-run variation.

Report milliseconds for the requested configurations and GFLOP/s where useful. Identify the winning thread count for each implementation when reporting best-of-sweep figures. Use the measured variation to judge whether a small difference warrants further investigation.

Check which reference libraries loaded and quote the versions printed by the harness. For a team baseline, use `docs/benchmarks/TEMPLATE.md` and link the raw runs. For example, a teammate can ask “Use the matmul maintainer skill to compare this branch with main on 2048³ at 12 and 24 threads, including the tensor API.”

## Use prior findings to choose the next check

- Diagnose slow narrow or one-row shapes separately from large square GEMM. Inspect how rows and columns are assigned, how much data is packed, and whether increasing the team helps when the output is narrow.
- Treat chiplet placement, pinning, tuning parameters, and SIMD choices as hardware-specific. Check the M3 Pro and Ryzen records before applying a setting across architectures.
- For a gap after an idle period, run a controlled idle-gap comparison. The 5900X experiments found that longer worker spin helped calls after short idle gaps. Back-to-back training steps got most of their measured improvement from buffer reuse.
- If the kernel is fast and the tensor API is slow, inspect output size, allocation and reuse, and page faults. If the whole training step remains slow, profile the work around the products as well.
