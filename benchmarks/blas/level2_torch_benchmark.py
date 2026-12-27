"""PyTorch's matvec, gemv and ger on the CPU, timed like gpu_level2_benchmark's `wall` metric, so
the two CSVs can be put side by side: the same cases and shapes, f32 inputs built before timing,
the same thread caps (torch.set_num_threads), 3 warm-ups, 3 rounds of 9 samples, and each sample
one call plus reading one element of its result. Same columns, device "torch-cpu".

    .venv-reference/Scripts/python benchmarks/blas/level2_torch_benchmark.py [--quick]

matvec is torch.mv, gemv torch.addmv (alpha 0.75, beta -0.5, A transposed for gemv_t) and ger
torch.addr (alpha 0.5, beta 1), as in the C++ benchmark. Views are built the same way (a transposed
or step-2 sliced A); torch reads them in place or copies them as it chooses, inside the timed call.
"""

import os
import statistics
import sys
import time

import torch


def host_values(n, seed):
    i = torch.arange(n, dtype=torch.int64)
    return (((i * 13 + seed) % 17) - 8).to(torch.float32) / 32.0


def matrix(rows, cols, view, seed):
    if view == "plain":
        return host_values(rows * cols, seed).reshape(rows, cols)
    if view == "transposed":
        return host_values(rows * cols, seed).reshape(cols, rows).t()
    return host_values(4 * rows * cols, seed).reshape(2 * rows, 2 * cols)[::2, ::2]


def make_call(op, rows, cols, view):
    if op == "ger":
        x, y, a = host_values(rows, 1), host_values(cols, 2), matrix(rows, cols, view, 3)
        return lambda: torch.addr(a, x, y, alpha=0.5)
    a = matrix(rows, cols, view, 1)
    transpose = op == "gemv_t"
    x = host_values(rows if transpose else cols, 2)
    if op == "matvec":
        return lambda: torch.mv(a, x)
    y = host_values(cols if transpose else rows, 3)
    op_a = a.t() if transpose else a
    return lambda: torch.addmv(y, op_a, x, beta=-0.5, alpha=0.75)


def nbytes(op, rows, cols):
    if op == "ger":
        return 4.0 * (rows + cols + 2 * rows * cols)
    outputs = cols if op == "gemv_t" else rows
    return 4.0 * (rows * cols + rows + cols + (0 if op == "matvec" else outputs))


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
    for op in ("matvec", "gemv_n", "gemv_t", "ger"):
        for n, label in ((256, "small"), (1024, "medium"), (4096, "large")):
            if not quick or n == 1024:
                cases.append((op, label, n, n, "plain"))
    if not quick:
        cases += [
            ("gemv_n", "tall", 65536, 32, "plain"),
            ("gemv_t", "tall", 65536, 32, "plain"),
            ("gemv_n", "wide", 32, 65536, "plain"),
            ("gemv_t", "wide", 32, 65536, "plain"),
            ("matvec", "one row", 1, 1 << 20, "plain"),
            ("gemv_n", "transposed view", 4096, 4096, "transposed"),
            ("gemv_n", "sliced view", 1024, 1024, "sliced"),
            ("ger", "tall", 65536, 32, "plain"),
            ("ger", "wide", 32, 65536, "plain"),
            ("ger", "transposed a", 4096, 4096, "transposed"),
        ]
    logical = os.cpu_count() or 1
    caps = sorted({1, max(1, logical // 2), logical})
    print("device,threads,op,case,rows,cols,view,metric,round,median_ms,min_ms,max_ms,gb_per_s,samples_ms")
    for threads in caps:
        torch.set_num_threads(threads)
        for op, label, rows, cols, view in cases:
            call = make_call(op, rows, cols, view)

            def sample():
                start = time.perf_counter()
                call().reshape(-1)[0].item()
                return (time.perf_counter() - start) * 1e3

            for _ in range(3):
                sample()
            for rnd in range(rounds):
                samples = [sample() for _ in range(9)]
                median = statistics.median(samples)
                print(f"torch-cpu,{threads},{op},{label},{rows},{cols},{view},wall,{rnd},"
                      f"{median:.6g},{min(samples):.6g},{max(samples):.6g},"
                      f"{nbytes(op, rows, cols) / (median * 1e6):.6g},"
                      + ";".join(f"{s:.6g}" for s in samples), flush=True)


if __name__ == "__main__":
    print(f"# torch {torch.__version__}, {torch.get_num_threads()} default threads", file=sys.stderr)
    main()
