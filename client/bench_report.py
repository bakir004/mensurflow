"""Runs the ours-vs-PyTorch benchmark and writes docs/BENCHMARKS.md.

    make && uv run client/bench_report.py [--runs 30] [--devices cpu,metal:0,vulkan:0] [--skip-tune]

1. Tuning: for every one of our devices, build/client/bench --tune-only --autotune --tune-method systematic
   calls each case once, so every size of every op is searched exhaustively (every valid point) and stored
   in the tuning file (bench_tuning.txt, or --tuning-file). Sizes already in the file are not searched again.
2. Benchmark: for every device, ours (reading the tuning file) and PyTorch on the same hardware: cpu with
   cpu, metal with mps, cuda with cuda, vulkan with mps (the same GPU through Metal).
3. The report: every case side by side, with times, memory and whether both computed the same numbers.
"""
import argparse
import datetime
import json
import math
import os
import platform
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "build", "client", "bench")


def run_lines(cmd, log):
    """Runs cmd, returns its stdout's JSON lines; stderr (tuning progress) goes to the log file."""
    print("$", " ".join(cmd), flush=True)
    with open(log, "a") as err:
        out = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=err, text=True)
    rows = []
    for line in out.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            rows.append(json.loads(line))
    if out.returncode != 0:
        print(f"  exit {out.returncode}", flush=True)
    return rows


def our_devices():
    out = subprocess.run([os.path.join(ROOT, "build", "client", "devices")], cwd=ROOT, stdout=subprocess.PIPE,
                         text=True).stdout
    found = []
    for name in ("cuda:0", "metal:0", "vulkan:0"):
        if name in out:
            found.append(name)
    return found + ["cpu"]


def torch_device_for(ours):
    if ours.startswith("cuda"):
        return "cuda"
    if ours.startswith("metal") or ours.startswith("vulkan"):
        return "mps"
    return "cpu"


def us(v):
    if v is None:
        return "—"
    if v >= 10000:
        return f"{v / 1000:.1f} ms"
    if v >= 1000:
        return f"{v / 1000:.2f} ms"
    return f"{v:.0f} µs" if v >= 100 else f"{v:.1f} µs"


def mb(v):
    if v is None:
        return "—"
    if v == 0:
        return "0"
    if v < 1 << 20:
        return f"{v / 1024:.0f} KB"
    return f"{v / (1 << 20):.1f} MB"


def same(a, b):
    """Both sides computed the same numbers: the absolute sums agree to 1e-3 (float32, other summation order)."""
    x, y = a.get("abs_checksum"), b.get("abs_checksum")
    if x is None or y is None:
        return "—"
    return "yes" if abs(x - y) <= 1e-3 * max(abs(x), abs(y), 1e-30) else f"**no** ({x:.6g} vs {y:.6g})"


def ratio(ours, torch, key="median_us"):
    """How many times faster we are (> 1) or slower (< 1)."""
    if not ours or not torch or key not in ours or key not in torch:
        return None
    return torch[key] / ours[key]


def ratio_text(r):
    if r is None:
        return "—"
    return f"**{r:.2f}×**" if r >= 1 else f"{r:.2f}×"


def git_commit():
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stdout=subprocess.PIPE,
                             text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, stdout=subprocess.PIPE,
                               text=True).stdout.strip()
        return sha + (" + uncommitted changes" if dirty else "")
    except OSError:
        return "unknown"


def cpu_name():
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], stdout=subprocess.PIPE,
                              text=True).stdout.strip() or platform.processor()
    except OSError:
        return platform.processor()


def tuning_lines(path):
    if not os.path.exists(path):
        return []
    return [l.rstrip("\n") for l in open(path) if l.strip() and not l.startswith("#")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--devices", help="ours, comma separated (default: every device this machine has)")
    parser.add_argument("--skip-tune", action="store_true")
    parser.add_argument("--tune-runs", type=int, default=3, help="timed runs per tuning point")
    parser.add_argument("--tune-seconds", type=float, default=60, help="the longest one search may take")
    parser.add_argument("--tune-method", default="genetic",
                        help="systematic only finishes small spaces within --tune-seconds; it walks in index order")
    parser.add_argument("--tuning-file", default="bench_tuning.txt")
    parser.add_argument("--suite", default="kernels,programs", help="kernels, programs, ops, comma separated")
    parser.add_argument("--out", help="default: docs/BENCHMARKS.md, or docs/OPS_BENCHMARKS.md for --suite ops")
    args = parser.parse_args()

    if not args.out:
        args.out = os.path.join("docs", "OPS_BENCHMARKS.md" if args.suite == "ops" else "BENCHMARKS.md")
    devices = args.devices.split(",") if args.devices else our_devices()
    log = os.path.join(ROOT, "build", "bench_log.txt")
    open(log, "w").close()
    tune_seconds = {}

    if not args.skip_tune:
        for d in devices:
            start = time.time()
            run_lines([BENCH, "--device", d, "--suite", args.suite, "--tune-only", "--autotune", "--tune-method", args.tune_method,
                       "--tune-runs", str(args.tune_runs), "--tune-seconds", str(args.tune_seconds), "--tuning-file", args.tuning_file], log)
            tune_seconds[d] = time.time() - start
            print(f"  tuned {d} in {tune_seconds[d]:.0f} s", flush=True)

    results = {}  # device -> {"ours": rows, "torch": rows}
    for d in devices:
        ours = run_lines([BENCH, "--device", d, "--suite", args.suite, "--runs", str(args.runs), "--tuning-file",
                          args.tuning_file], log)
        torch_rows = run_lines(["uv", "run", "client/bench.py", "--device", torch_device_for(d), "--suite", args.suite,
                                "--runs", str(args.runs)], log)
        results[d] = {"ours": ours, "torch": torch_rows}
    json.dump({"devices": devices, "results": results, "tune_seconds": tune_seconds},
              open(os.path.join(ROOT, "build", f"bench_results_{args.suite.replace(',', '_')}.json"), "w"), indent=1)

    write_report(args, devices, results, tune_seconds)
    print("wrote", args.out)


def case_rows(rows):
    return {(r["suite"], r["name"], r["shape"]): r for r in rows if "suite" in r}


def geomean(values):
    values = [v for v in values if v and v > 0]
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else None


def summary(w, devices, results, suites):
    """Per device: how many cases we are faster in, and the geometric mean of torch time / ours."""
    w("## Summary")
    w("")
    w("Speed is PyTorch's time divided by ours (above 1: we are faster); the mean is geometric, so a case 2×")
    w("faster and one 2× slower cancel. Cases with an error or a different result are left out of the means.")
    w("")
    w("| Ours | PyTorch | Cases | We are faster | Mean speed | Mean speed, streamed | Same result |")
    w("|---|---|---|---|---|---|---|")
    for d in devices:
        ours = case_rows(results[d]["ours"])
        torch_rows = case_rows(results[d]["torch"])
        keys = [k for k in ours if k[0] in suites and k in torch_rows and "median_us" in ours[k] and "median_us" in torch_rows[k]]
        agree = [k for k in keys if same(ours[k], torch_rows[k]) == "yes"]
        faster = sum(1 for k in agree if ratio(ours[k], torch_rows[k]) >= 1)
        mean = geomean([ratio(ours[k], torch_rows[k]) for k in agree])
        streamed = geomean([ratio(ours[k], torch_rows[k], "streamed_us") for k in agree])
        w(f"| `{d}` | `{torch_device_for(d)}` | {len(keys)} | {faster} of {len(agree)} | {ratio_text(mean)} | "
          f"{ratio_text(streamed)} | {len(agree)} of {len(keys)} |")
    w("")


def write_report(args, devices, results, tune_seconds):
    lines = []
    w = lines.append
    first_torch = next((r for d in devices for r in results[d]["torch"] if "torch" in r), {})
    w("# Benchmarks: mensurflow against PyTorch")
    w("")
    w(f"Measured {datetime.date.today().isoformat()} on {cpu_name()}, {platform.system()} {platform.mac_ver()[0] or platform.release()}; "
      f"PyTorch {first_torch.get('torch', '?')} (CPU threads: {first_torch.get('threads', '?')}); mensurflow at {git_commit()}.")
    w("")
    w("Regenerate with `make && uv run client/bench_report.py` (the tables are rewritten; the findings are written by hand).")
    w("")
    w("## How it was measured")
    w("")
    w("- **The same work on both sides.** `client/bench.cpp` and `client/bench.py` list the same cases with the same")
    w("  inputs: a hash of the element index, exact in float32, so both sides get identical values. Each of our calls")
    w("  has a one-call PyTorch counterpart (`dot`, `mm`, `addmm` with alpha, beta or a bias row), so neither side")
    w("  launches extra kernels. The *same result* column compares the sum of |values| of every output (1e-3 relative).")
    w("- **The same hardware.** Our `cpu` against torch `cpu`, `metal` against `mps`, `cuda` against `cuda`. Vulkan has")
    w("  no PyTorch backend: it is compared against `mps`, which runs on the same GPU through Metal.")
    w("- **Timing.** Inputs are made and moved to the device first. One call = run the case, then wait for the device")
    w("  (`synchronize`), so GPU work is counted to its end. Warm-up calls for at least 0.25 s (so the GPU has")
    w(f"  raised its clock), then {args.runs} timed calls; the table shows the median wall time per call.")
    w("  *Streamed* is the other way a program runs: 20 calls queued back to back with one wait at the end,")
    w("  divided by 20 (median of 5 batches), so the GPU never waits for the host between calls.")
    w("- **Memory.** One run on its own, after emptying the allocator's cache: the most device memory the run held")
    w("  above its inputs. Ours: `DeviceStats::peak_bytes` (every buffer held, including ones freed into the reuse")
    w("  pool). PyTorch: live tensor bytes (`current_allocated_memory` after every op on MPS, `max_memory_allocated`")
    w("  on CUDA). Our CPU has no allocation counter, so CPU memory is not compared per case.")
    w("- **Auto-tuning first.** Before measuring, every size of every op was tuned on every device of ours with")
    w(f"  `--autotune --tune-method {args.tune_method} --tune-seconds {args.tune_seconds:g}` ({args.tune_runs} timed runs per point")
    w("  after a warm-up), and the winner stored in the tuning file, which the measured runs then read. One search")
    w(f"  stops after {args.tune_seconds:g} s or 200 measured points, whichever comes first: small spaces (the CPU's 22 points)")
    w("  are searched completely, Vulkan gemm's 11,440 valid points are not, so its tiles are the best the search found, and the")
    w("  final check keeps the defaults if they are faster. PyTorch runs as it ships: its libraries (Accelerate/MKL,")
    w("  MPS, cuBLAS) choose their own kernels.")
    w("")

    if tune_seconds:
        total = sum(tune_seconds.values())
        w(f"Tuning took {total / 60:.0f} minutes in all. The cases call the ops with the device on auto (each runs")
        w("where its inputs are), and tuning an auto call searches every device, so the first pass searched all of")
        w("them and recorded the fastest device too; the passes for the other devices found every size done.")
        w("")

    suites = [s for s in ("kernels", "programs", "ops") if s in args.suite.split(",")]
    summary(w, devices, results, suites)

    # Per device and suite.
    for suite, title in (("kernels", "Kernels"), ("programs", "Programs"), ("ops", "Every op")):
        if suite not in suites:
            continue
        w(f"## {title}")
        w("")
        if suite == "programs":
            w("- `linear_stack`: four layers h = h·W + b of 1024×1024 (gemm with a bias row / `addmm`), each depending on the last.")
            w("- `attention`: 8 independent heads of softmax-free attention, (Q·Kᵀ/8)·V with seq 1024 and d 64.")
            w("- `matrix_power`: A⁸ of a 1024×1024 matrix by seven dependent matmuls.")
            w("")
        for d in devices:
            ours = case_rows(results[d]["ours"])
            torch_rows = case_rows(results[d]["torch"])
            keys = [k for k in ours if k[0] == suite]
            if not keys:
                continue
            td = torch_device_for(d)
            w(f"### Ours on `{d}` against torch `{td}`")
            w("")
            gpu = d != "cpu"
            head = "| Case | Shape | Ours | PyTorch | Speed (torch time / ours) | Streamed: ours | Streamed: PyTorch | Streamed: speed |"
            sep = "|---|---|---|---|---|---|---|---|"
            if gpu:
                head += " Ours: memory | PyTorch: memory |"
                sep += "---|---|"
            head += " Same result |"
            sep += "---|"
            w(head)
            w(sep)
            for k in keys:
                o, t = ours[k], torch_rows.get(k, {})
                if "error" in o:
                    ours_cell = "no kernel" if "no kernel" in o["error"] else "error"
                    row = f"| `{k[1]}` | {k[2]} | {ours_cell} | {us(t.get('median_us'))} | — | — | {us(t.get('streamed_us'))} | — |"
                    if gpu:
                        row += f" — | {mb(t.get('peak_bytes'))} |"
                    w(row + " — |")
                    continue
                row = (f"| `{k[1]}` | {k[2]} | {us(o.get('median_us'))} | {us(t.get('median_us'))} | {ratio_text(ratio(o, t))} "
                       f"| {us(o.get('streamed_us'))} | {us(t.get('streamed_us'))} | {ratio_text(ratio(o, t, 'streamed_us'))} |")
                if gpu:
                    row += f" {mb(o.get('peak_bytes'))} | {mb(t.get('peak_bytes'))} |"
                w(row + f" {same(o, t)} |")
            w("")

    # The best of each side, per case: what a program gets when it picks the device (our tuned device choice).
    w("## The best of each side")
    w("")
    w("Per case, the fastest of our devices against the fastest PyTorch device. This is what a program gets when")
    w("it moves its data where the tuning file says (`matmul_device()` and friends).")
    w("")
    w("| Case | Shape | Ours: best | PyTorch: best | Speed |")
    w("|---|---|---|---|---|")
    keys = []
    for d in devices:
        for k in case_rows(results[d]["ours"]):
            if k not in keys:
                keys.append(k)
    for k in keys:
        best_o, best_t = None, None
        for d in devices:
            o = case_rows(results[d]["ours"]).get(k)
            t = case_rows(results[d]["torch"]).get(k)
            if o and "median_us" in o and (best_o is None or o["median_us"] < best_o[1]["median_us"]):
                best_o = (d, o)
            if t and "median_us" in t and (best_t is None or t["median_us"] < best_t[1]["median_us"]):
                best_t = (torch_device_for(d), t)
        if not best_o or not best_t:
            continue
        w(f"| `{k[1]}` | {k[2]} | {us(best_o[1]['median_us'])} on `{best_o[0]}` | {us(best_t[1]['median_us'])} on `{best_t[0]}` "
          f"| {ratio_text(ratio(best_o[1], best_t[1]))} |")
    w("")

    w("## Process memory")
    w("")
    w("The most resident memory each benchmark process reached (`getrusage`), including the runtime itself: the")
    w("C++ binary against the Python interpreter with PyTorch loaded. The inputs of the largest case (two 16 M-element")
    w("vectors, 128 MB) are part of both.")
    w("")
    w("| Device | Ours | PyTorch |")
    w("|---|---|---|")
    for d in devices:
        o = next((r for r in results[d]["ours"] if "process_max_rss_bytes" in r), {})
        t = next((r for r in results[d]["torch"] if "process_max_rss_bytes" in r), {})
        w(f"| `{d}` / `{torch_device_for(d)}` | {mb(o.get('process_max_rss_bytes'))} | {mb(t.get('process_max_rss_bytes'))} |")
    w("")

    entries = tuning_lines(os.path.join(ROOT, args.tuning_file))
    if entries and len(entries) > 60:  # every op: too many to list
        w("## What the tuning chose")
        w("")
        w(f"`{args.tuning_file}` holds {len(entries)} entries (op | machine | user parameters | kernel parameters |")
        w("times: best and default); the measured runs read them.")
        w("")
    elif entries:
        w("## What the tuning chose")
        w("")
        w(f"The entries of `{args.tuning_file}` that the measured runs read (op | machine | user parameters | kernel")
        w("parameters | times: best and default).")
        w("")
        w("```")
        for e in entries:
            w(e)
        w("```")
        w("")

    w("## Findings")
    w("")
    w("<!-- findings -->")
    w("")
    out = os.path.join(ROOT, args.out)
    old = open(out).read() if os.path.exists(out) else ""
    text = "\n".join(lines)
    if "<!-- findings -->" in old:  # keep the hand-written findings
        kept = old.split("<!-- findings -->", 1)[1].strip("\n")
        text = text.replace("<!-- findings -->", "<!-- findings -->\n" + kept, 1)
    open(out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
