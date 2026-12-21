#!/usr/bin/env python3
"""PyTorch side of the Benchmarks page. Prints one JSON object, like observe.

    torch_bench.py kernel  --op matmul --size 256 --device cpu|mps|cuda [--timing duration|count] [--value 1]
    torch_bench.py program --name mlp --device cpu|mps|cuda [--iterations 10]
    torch_bench.py list

What is timed, kept as close to the kernel as Python allows:
  - Inputs are made on the device before timing, and every op gets warm-up calls first.
  - kernel_ms, the number compared with ours:
      cpu:       the profiler's CPU time of the outermost aten op per call (torch's dispatcher entry to
                 return), which leaves the Python interpreter and the binding out;
      mps, cuda: device events recorded around back-to-back calls, divided by the calls: the GPU's
                 own time, with no host synchronization inside.
  - wall_ms: median of single synchronized calls, Python included, as a user sees one call.
Threads: MENSURFLOW_TORCH_THREADS (serve.py sets it to the dashboard's Threads setting).
"""

import argparse
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fail(message):
    print(json.dumps({"fatal": message}))
    sys.exit(0)


try:
    import torch
except ImportError:
    fail("PyTorch is not installed: pip install -r observability/requirements-bench.txt")

sys.path.insert(0, str(HERE))
from torch_ops import OPS  # noqa: E402


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def check_device(device):
    if device == "cuda" and not torch.cuda.is_available():
        fail("PyTorch has no CUDA device here")
    if device == "mps" and not torch.backends.mps.is_available():
        fail("PyTorch has no MPS device here")


def timed_calls(fn, device, timing, value):
    """Single synchronized calls, as many as fit in `value` seconds or exactly `value` calls."""
    samples = []
    start = time.perf_counter()
    while True:
        t0 = time.perf_counter()
        fn()
        sync(device)
        samples.append((time.perf_counter() - t0) * 1e3)
        if timing == "count" and len(samples) >= int(value):
            break
        if timing != "count" and time.perf_counter() - start >= float(value):
            break
    return samples


def device_kernel_ms(fn, device, calls):
    event = torch.cuda.Event if device == "cuda" else torch.mps.event.Event
    begin, end = event(enable_timing=True), event(enable_timing=True)
    sync(device)
    begin.record()
    for _ in range(calls):
        fn()
    end.record()
    sync(device)
    return begin.elapsed_time(end) / calls


def cpu_kernel_ms(fn, calls):
    """Mean CPU time of the outermost aten op per call, from the profiler."""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for _ in range(calls):
            fn()
    top = {}
    for event in prof.events():
        if not event.name.startswith("aten::"):
            continue
        parent = event.cpu_parent
        while parent is not None and not parent.name.startswith("aten::"):
            parent = parent.cpu_parent
        if parent is None:  # outermost aten op of a call
            top.setdefault(event.name, []).append(event.cpu_time_total / 1e3)
    if not top:
        return None
    # The op called once per call (a composite such as F.pad may run several outermost ops).
    total = sum(sum(times) for times in top.values())
    return total / calls


def cmd_kernel(options):
    device = options.device
    check_device(device)
    make = OPS.get(options.op)
    if make is None:
        fail(f"no PyTorch counterpart for {options.op}")
    with torch.no_grad():
        fn, inputs = make(options.size, device)
        for _ in range(3):
            fn()
        sync(device)
        samples = timed_calls(fn, device, options.timing, options.value)
        calls = max(5, min(len(samples), 200))
        kernel = cpu_kernel_ms(fn, calls) if device == "cpu" else device_kernel_ms(fn, device, calls)
    print(json.dumps({"op": options.op, "size": options.size, "device": device,
                      "torch_version": torch.__version__, "threads": torch.get_num_threads(),
                      "inputs": [list(t.shape) for t in inputs], "calls": len(samples),
                      "wall_ms": statistics.median(samples), "kernel_ms": kernel}))


def cmd_program(options):
    device = options.device
    check_device(device)
    path = HERE.parent / "programs" / "torch" / f"{options.name}.py"
    if not path.exists():
        fail(f"no PyTorch version of {options.name} (programs/torch/{options.name}.py)")
    spec = importlib.util.spec_from_file_location(f"program_{options.name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    marks = {}

    def begin():
        sync(device)
        marks["begin"] = time.perf_counter()

    def end():
        sync(device)
        marks["end"] = time.perf_counter()

    module.run(torch.device(device), 1, lambda: None, lambda: None)  # warm-up
    module.run(torch.device(device), options.iterations, begin, end)
    total = (marks["end"] - marks["begin"]) * 1e3
    print(json.dumps({"program": options.name, "device": device, "torch_version": torch.__version__,
                      "iterations": options.iterations, "total_ms": total,
                      "iteration_ms": total / options.iterations}))


def main():
    if os.environ.get("MENSURFLOW_TORCH_THREADS"):
        torch.set_num_threads(int(os.environ["MENSURFLOW_TORCH_THREADS"]))
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["kernel", "program", "list"])
    parser.add_argument("--op")
    parser.add_argument("--name")
    parser.add_argument("--size", type=int, default=1 << 20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--timing", default="duration")
    parser.add_argument("--value", type=float, default=1.0)
    parser.add_argument("--iterations", type=int, default=10)
    options = parser.parse_args()
    if options.command == "list":
        print(json.dumps({"ops": sorted(OPS), "torch_version": torch.__version__}))
    elif options.command == "kernel":
        cmd_kernel(options)
    else:
        cmd_program(options)


if __name__ == "__main__":
    main()
