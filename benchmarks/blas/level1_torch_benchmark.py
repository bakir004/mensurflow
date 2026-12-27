"""PyTorch's dot, scal, asum, nrm2 and copy on the CPU, timed like gpu_level1_benchmark's `wall`
metric, so the two CSVs can be put side by side: the same cases and sizes, f32 inputs built before
timing, the same thread caps (torch.set_num_threads), 3 warm-ups, 3 rounds of 9 samples, and each
sample one call plus reading one element of its result. Same columns, device "torch-cpu".

    .venv-reference/Scripts/python benchmarks/blas/level1_torch_benchmark.py [--quick]

dot is torch.dot, scal 0.75 * x, asum torch.linalg.vector_norm(x, 1), nrm2
torch.linalg.vector_norm(x) and copy x.contiguous() (x.clone() for a contiguous x, which
contiguous() would return as is). Views are built the same way (every second element, or a
transposed square); torch reads them in place or copies them as it chooses, inside the timed call.
"""

import math
import os
import statistics
import sys
import time

import torch


def host_values(n, seed):
    i = torch.arange(n, dtype=torch.int64)
    return (((i * 13 + seed) % 17) - 8).to(torch.float32) / 32.0


def operand(n, view, seed):
    if view == "plain":
        return host_values(n, seed)
    if view == "stepped":
        return host_values(2 * n, seed)[::2]
    side = math.isqrt(n - 1) + 1
    return host_values(side * side, seed).reshape(side, side).t()


def make_call(op, n, view):
    x = operand(n, view, 1)
    if op == "dot":
        y = operand(n, view, 2)
        return lambda: torch.dot(x, y)
    if op == "scal":
        return lambda: 0.75 * x
    if op == "asum":
        return lambda: torch.linalg.vector_norm(x, 1)
    if op == "nrm2":
        return lambda: torch.linalg.vector_norm(x)
    return (lambda: x.clone()) if x.is_contiguous() else (lambda: x.contiguous())


def nbytes(op, n):
    return 4.0 * (2 * n if op in ("dot", "scal", "copy") else n)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true")
    group.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    quick = args.quick
    rounds = 1 if quick else args.rounds
    if rounds < 1:
        parser.error("--rounds must be positive")
    cases = []
    for op in ("dot", "scal", "asum", "nrm2", "copy"):
        for n, label in ((4096, "small"), (1 << 20, "medium"), (1 << 24, "large")):
            if not quick or n == 1 << 20:
                cases.append((op, label, n, "plain"))
    if not quick:
        cases += [(op, "stepped", 1 << 22, "stepped") for op in ("dot", "scal", "asum", "nrm2", "copy")]
        cases.append(("copy", "transposed", 4096 * 4096, "transposed"))
    logical = os.cpu_count() or 1
    caps = sorted({1, max(1, logical // 2), logical})
    print("device,threads,op,case,n,view,metric,round,median_ms,min_ms,max_ms,gb_per_s,samples_ms")
    for threads in caps:
        torch.set_num_threads(threads)
        for op, label, n, view in cases:
            call = make_call(op, n, view)

            def sample():
                start = time.perf_counter()
                call().reshape(-1)[0].item()
                return (time.perf_counter() - start) * 1e3

            for _ in range(3):
                sample()
            for rnd in range(rounds):
                samples = [sample() for _ in range(9)]
                median = statistics.median(samples)
                print(f"torch-cpu,{threads},{op},{label},{n},{view},wall,{rnd},"
                      f"{median:.6g},{min(samples):.6g},{max(samples):.6g},"
                      f"{nbytes(op, n) / (median * 1e6):.6g},"
                      + ";".join(f"{s:.6g}" for s in samples), flush=True)


if __name__ == "__main__":
    print(f"# torch {torch.__version__}, {torch.get_num_threads()} default threads", file=sys.stderr)
    main()
