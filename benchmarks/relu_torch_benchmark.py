"""PyTorch's relu, timed like gpu_relu_benchmark's `wall` metric, so the two CSVs can be put side by
side: the same cases, values and thread caps, 3 warm-ups, rounds of 9 samples, each sample one call
plus reading one element of its result. Runs on the CPU (device "torch-cpu") and, when this PyTorch
has CUDA, on the GPU with the inputs already there ("torch-cuda").

    .venv-reference/Scripts/python benchmarks/relu_torch_benchmark.py [--quick | --rounds N]

torch.relu of a view may keep the view's memory layout (a transposed input gives a transposed
output), while mensurflow always returns a row-major tensor. The `transposed` case therefore also
has a `transposed+contiguous` row, which makes torch do the same work.
"""

import argparse
import math
import os
import statistics
import sys
import time

import torch


def host_values(n):
    i = torch.arange(n, dtype=torch.int64)
    return (((i * 13 + 1) % 17) - 8).to(torch.float32) / 32.0


def make_call(view, n, device):
    if view == "stepped":
        x = host_values(2 * n).to(device)[::2]
        return lambda: torch.relu(x)
    if view == "plain":
        x = host_values(n).to(device)
        return lambda: torch.relu(x)
    side = math.isqrt(n)
    x = host_values(n).reshape(side, side).to(device)
    if view == "matmul":
        return lambda: torch.relu(x @ x)
    t = x.t()
    if view == "transposed":
        return lambda: torch.relu(t)
    return lambda: torch.relu(t).contiguous()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true")
    group.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    rounds = 1 if args.quick else args.rounds
    if rounds < 1:
        parser.error("--rounds must be positive")
    cases = [("medium", 1 << 20, "plain")]
    if not args.quick:
        cases = [("small", 4096, "plain"), ("medium", 1 << 20, "plain"), ("large", 1 << 24, "plain"),
                 ("stepped", 1 << 22, "stepped"), ("transposed", 1 << 24, "transposed"),
                 ("transposed+contiguous", 1 << 24, "transposed+contiguous"),
                 ("after matmul", 1 << 20, "matmul")]
    logical = os.cpu_count() or 1
    runs = [("cpu", threads) for threads in sorted({1, max(1, logical // 2), logical})]
    if torch.cuda.is_available():
        runs.append(("cuda", logical))
    print("device,threads,op,case,n,view,metric,round,median_ms,min_ms,max_ms,gb_per_s,samples_ms")
    for device, threads in runs:
        torch.set_num_threads(threads)
        for label, n, view in cases:
            call = make_call(view, n, device)

            def sample():
                start = time.perf_counter()
                call()[(0,) * (1 if view in ("plain", "stepped") else 2)].item()
                return (time.perf_counter() - start) * 1e3

            for _ in range(3):
                sample()
            for rnd in range(rounds):
                samples = [sample() for _ in range(9)]
                median = statistics.median(samples)
                rate = 0.0 if view == "matmul" else 8.0 * n / (median * 1e6)
                print(f"torch-{device},{threads},relu,{label},{n},{view},wall,{rnd},{median:.6g},"
                      f"{min(samples):.6g},{max(samples):.6g},{rate:.6g},"
                      + ";".join(f"{s:.6g}" for s in samples), flush=True)


if __name__ == "__main__":
    print(f"# torch {torch.__version__}, {torch.get_num_threads()} default threads", file=sys.stderr)
    main()
