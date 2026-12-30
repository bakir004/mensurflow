"""Replay gpu_reduction_benchmark rows with PyTorch on the same CPU or CUDA device."""

import argparse
import csv
import statistics
import sys
import time

import torch


def measure(row):
    device = torch.device(row["device"])
    torch.set_num_threads(int(row["cpu_thread_cap"]))
    n = int(row["n"])
    op = {"sum": torch.sum, "mean": torch.mean, "max": torch.max, "min": torch.min}[row["op"]]
    stride = int(row.get("stride", 1))
    host = (torch.arange(n * stride) % 31 - 14).float() / 16
    # Upload the base storage first so stepped views retain their stride on CUDA.
    x = host.to(device)
    if "axis" in row:
        rows, cols = int(row["rows"]), int(row["cols"])
        axis, keep = int(row["axis"]), bool(int(row["keepdim"]))
        if row["layout"] == "transposed":
            host, x = host.view(cols, rows).t(), x.view(cols, rows).t()
        else:
            host, x = host.view(rows, cols), x.view(rows, cols)
        if x.stride(axis) != int(row["axis_stride"]):
            raise ValueError("input stride mismatch")
        params = {"dim": axis, "keepdim": keep}
    else:
        host, x = host[::stride], x[::stride]
        params = {}
    expected = op(host.double(), **params).float()
    result = op(x, **params)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)

    # Same three warmups and two calibration calls as the C++ harness. Read after timing.
    samples = []
    for i in range(5 + len(row["samples_ms"].split(";"))):
        start = time.perf_counter_ns()
        result = op(x, **params)
        if x.is_cuda:
            torch.cuda.synchronize(device)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        result.cpu().flatten()[0].item()
        if i >= 5:
            samples.append(elapsed)
    median = statistics.median(samples)
    return dict(row, device="torch-" + str(device), median_ms=median, min_ms=min(samples),
                max_ms=max(samples), elements_per_s=n * 1000 / median,
                samples_ms=";".join(map(str, samples)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="CSV from gpu_reduction_benchmark")
    parser.add_argument("--device", default="cpu:0", help="cpu:0 or cuda:0")
    args = parser.parse_args()
    print(f"PyTorch {torch.__version__} on {args.device}", file=sys.stderr)
    with open(args.csv, encoding="utf-8-sig", newline="") as source:
        rows = [r for r in csv.DictReader(source) if r["device"] == args.device]
    count = 10 if rows and "axis" in rows[0] else 8
    if len(rows) != count:
        parser.error(f"expected {count} rows for {args.device}, found {len(rows)}")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(measure(row))


if __name__ == "__main__":
    main()
