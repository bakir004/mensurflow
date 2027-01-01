"""PyTorch against ours: the same kernels and programs as client/bench.cpp, on the same inputs, timed the same
way. Prints one JSON object per case; client/bench_report.py runs both sides and writes the report.

    uv run client/bench.py --device metal [--suite kernels|programs|all] [--runs N] [--only NAME]

Timing: the inputs are made and moved to the device first; one call is "run the case, then wait for the
device" (torch.mps/cuda.synchronize), so GPU work is counted to the end. Three warm-up calls are not counted;
the reported time is the median. Each call is the single PyTorch call that does the same work as ours
(addmm for a gemm with alpha, beta or a bias), so neither side pays for extra kernels.
Memory: the peak of live tensor bytes during one run, above the inputs (CUDA: max_memory_allocated; MPS:
current_allocated_memory after every op), and what the allocator reserved from the driver for it.
"""
import argparse
import json
import resource
import sys
import time

import torch

from ops_cases import add_op_cases


def pick_device(name):
    if name is None:
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name.startswith("metal") or name.startswith("vulkan"):  # vulkan: the same GPU, through Metal
        return torch.device("mps")
    if name == "cuda":
        return torch.device("cuda:0")
    return torch.device(name.split(":")[0] if name.startswith("cpu") else name)


DEV = None


def sync():
    if DEV.type == "mps":
        torch.mps.synchronize()
    elif DEV.type == "cuda":
        torch.cuda.synchronize(DEV)


class Memory:
    """Peak live bytes above a baseline; tick() after every op on MPS, which has no peak counter."""

    def __init__(self):
        self.peak = 0
        self.base = 0

    def now(self):
        if DEV.type == "mps":
            return torch.mps.current_allocated_memory()
        if DEV.type == "cuda":
            return torch.cuda.memory_allocated(DEV)
        return 0

    def tick(self):
        self.peak = max(self.peak, self.now())


MEM = Memory()


def tick():
    if DEV.type == "mps":
        MEM.tick()


def make_input(shape, seed, scale):
    """The same values as input() in bench.cpp: a multiplicative hash's top 24 bits as k / 2^23 - 1."""
    count = 1
    for size in shape:
        count *= size
    i = torch.arange(1, count + 1, dtype=torch.int64)
    h = (i * 2654435761 + seed * 40503) & 0xFFFFFFFF
    values = ((h >> 8).to(torch.float64) / 8388608.0 - 1.0) * scale
    return values.to(torch.float32).reshape(shape).to(DEV)


def cases():
    """Every case, in the same order and with the same names, shapes and seeds as bench.cpp."""
    out = []

    def add(suite, name, shape, make):
        out.append((suite, name, shape, make))

    for n in (4096, 1 << 20, 1 << 24):
        def make(n=n):
            x, y = make_input([n], 1, 1), make_input([n], 2, 1)
            return lambda: [torch.dot(x, y)]
        add("kernels", "dot", str(n), make)
    for n in (64, 256, 1024, 2048):
        def make(n=n):
            a, b = make_input([n, n], 3, 1), make_input([n, n], 4, 1)
            return lambda: [torch.mm(a, b)]
        add("kernels", "matmul", f"{n}x{n}x{n}", make)
    n = 1024

    def make_trans_b():
        a, b = make_input([n, n], 5, 1), make_input([n, n], 6, 1)
        return lambda: [torch.mm(a, b.t())]

    def make_alpha_beta():
        a, b, c = make_input([n, n], 5, 1), make_input([n, n], 6, 1), make_input([n, n], 7, 1)
        return lambda: [torch.addmm(c, a, b, beta=0.25, alpha=0.5)]

    def make_bias():
        a, b, bias = make_input([n, n], 5, 1), make_input([n, n], 6, 1), make_input([n], 8, 1)
        return lambda: [torch.addmm(bias, a, b)]

    add("kernels", "gemm_trans_b", "1024x1024x1024", make_trans_b)
    add("kernels", "gemm_alpha_beta", "1024x1024x1024", make_alpha_beta)
    add("kernels", "gemm_bias", "1024x1024x1024", make_bias)

    def make_linear_stack():
        x = make_input([1024, 1024], 10, 1)
        w = [make_input([1024, 1024], 11 + 2 * l, 1 / 32) for l in range(4)]
        b = [make_input([1024], 12 + 2 * l, 1) for l in range(4)]

        def run():
            h = x
            for wl, bl in zip(w, b):
                h = torch.addmm(bl, h, wl)
                tick()
            return [h]
        return run

    def make_attention():
        q, k, v = [], [], []
        for h in range(8):
            q.append(make_input([1024, 64], 20 + 3 * h, 1))
            k.append(make_input([1024, 64], 21 + 3 * h, 1))
            v.append(make_input([1024, 64], 22 + 3 * h, 1 / 1024))
        zero = torch.zeros((), device=DEV)

        def run():
            outputs = []
            for h in range(8):
                s = torch.addmm(zero, q[h], k[h].t(), beta=0, alpha=0.125)  # one kernel, like our gemm
                tick()
                outputs.append(torch.mm(s, v[h]))
                tick()
            return outputs
        return run

    def make_matrix_power():
        a = make_input([1024, 1024], 40, 1 / 16)

        def run():
            p = a
            for _ in range(7):
                p = torch.mm(p, a)
                tick()
            return [p]
        return run

    add("programs", "linear_stack", "4 layers, 1024x1024", make_linear_stack)
    add("programs", "attention", "8 heads, seq 1024, d 64", make_attention)
    add("programs", "matrix_power", "A^8, 1024x1024", make_matrix_power)
    add_op_cases(add, make_input, DEV, tick)
    return out


def main():
    global DEV
    parser = argparse.ArgumentParser()
    parser.add_argument("--device")
    parser.add_argument("--suite", default="all")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--only")
    args = parser.parse_args()
    DEV = pick_device(args.device)
    torch.set_grad_enabled(False)

    for suite, name, shape, make in cases():
        if (args.suite != "all" and suite not in args.suite.split(",")) or (args.only and name != args.only):
            continue
        row = {"side": "torch", "suite": suite, "name": name, "shape": shape, "device": str(DEV),
               "torch": torch.__version__, "threads": torch.get_num_threads()}
        try:
            run = make()
            sync()
            # Warm-up: at least 3 calls and 0.25 s, so a GPU has raised its clock before anything is timed.
            warm_start, i = time.perf_counter_ns(), 0
            while i < 3 or time.perf_counter_ns() - warm_start < 0.25e9:
                result = run()
                sync()
                i += 1

            # Memory: one run on its own, from an empty cache.
            del result
            sync()
            if DEV.type == "mps":
                torch.mps.empty_cache()
                reserved_before = torch.mps.driver_allocated_memory()
            elif DEV.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(DEV)
                reserved_before = torch.cuda.memory_reserved(DEV)
            MEM.base = MEM.peak = MEM.now()
            result = run()
            sync()
            MEM.tick()
            if DEV.type == "cuda":
                MEM.peak = torch.cuda.max_memory_allocated(DEV)
            if DEV.type == "mps":
                row["reserved_bytes"] = torch.mps.driver_allocated_memory() - reserved_before
            elif DEV.type == "cuda":
                row["reserved_bytes"] = torch.cuda.max_memory_reserved(DEV) - reserved_before

            times = []
            for _ in range(args.runs):
                start = time.perf_counter_ns()
                result = run()
                sync()
                times.append(time.perf_counter_ns() - start)
            times.sort()

            # Streamed: `batch` calls queued back to back, one wait at the end, as a program that does not read
            # its results in between. The time per call; the median of a few batches.
            batch, streamed = 20, []
            for _ in range(5):
                start = time.perf_counter_ns()
                for _ in range(batch):
                    result = run()
                sync()
                streamed.append((time.perf_counter_ns() - start) / batch)
            streamed.sort()
            row["streamed_us"] = streamed[len(streamed) // 2] / 1e3
            total = sum(float(t.cpu().double().sum()) for t in result)
            abs_total = sum(float(t.cpu().double().abs().sum()) for t in result)
            row.update({
                "median_us": times[len(times) // 2] / 1e3, "min_us": times[0] / 1e3,
                "p90_us": times[len(times) * 9 // 10] / 1e3, "runs": args.runs,
                "peak_bytes": MEM.peak - MEM.base if DEV.type != "cpu" else 0, "input_bytes": MEM.base,
                "checksum": total, "abs_checksum": abs_total,
            })
            print(json.dumps(row), flush=True)
        except Exception as error:  # one case failing does not stop the others (as in bench.cpp)
            print(json.dumps({**row, "error": f"{type(error).__name__}: {str(error).splitlines()[0][:200]}"}), flush=True)

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss = rss if sys.platform == "darwin" else rss * 1024  # bytes on macOS, kilobytes on Linux
    print(json.dumps({"side": "torch", "process_max_rss_bytes": rss}))


if __name__ == "__main__":
    main()
