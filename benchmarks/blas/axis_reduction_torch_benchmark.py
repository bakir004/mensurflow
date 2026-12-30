"""Replay gpu_reduction_benchmark --axis rows with PyTorch on the same CPU or CUDA device."""

import argparse
import csv
import statistics
import sys
import time

import torch


def measure(row):
    device = torch.device(row["device"])
    torch.set_num_threads(int(row["cpu_thread_cap"]))
    rows, cols = int(row["rows"]), int(row["cols"])
    axis, keep = int(row["axis"]), bool(int(row["keepdim"]))
    op = {"sum": torch.sum, "mean": torch.mean}[row["op"]]
    host = (torch.arange(rows * cols) % 31 - 14).float() / 16
    x = host.to(device)
    if row["layout"] == "transposed":
        host, x = host.view(cols, rows).t(), x.view(cols, rows).t()
    else:
        host, x = host.view(rows, cols), x.view(rows, cols)
    if x.stride(axis) != int(row["axis_stride"]):
        raise ValueError("input stride mismatch")
    expected = op(host.double(), dim=axis, keepdim=keep).float()
    result = op(x, dim=axis, keepdim=keep)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)

    # Same three warmups and two calibration calls as the C++ harness. Read after timing.
    samples = []
    for i in range(5 + len(row["samples_ms"].split(";"))):
        start = time.perf_counter_ns()
        result = op(x, dim=axis, keepdim=keep)
        if x.is_cuda:
            torch.cuda.synchronize(device)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        result.cpu().flatten()[0].item()
        if i >= 5:
            samples.append(elapsed)
    median = statistics.median(samples)
    return dict(row, device="torch-" + str(device), median_ms=median, min_ms=min(samples),
                max_ms=max(samples), elements_per_s=rows * cols * 1000 / median,
                samples_ms=";".join(map(str, samples)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="CSV from gpu_reduction_benchmark --axis")
    parser.add_argument("--device", default="cpu:0", help="cpu:0 or cuda:0")
    args = parser.parse_args()
    print(f"PyTorch {torch.__version__} on {args.device}", file=sys.stderr)
    with open(args.csv, encoding="utf-8-sig", newline="") as source:
        rows = [r for r in csv.DictReader(source) if r["device"] == args.device]
    if len(rows) != 10:
        parser.error(f"expected 10 axis rows for {args.device}, found {len(rows)}")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(measure(row))


if __name__ == "__main__":
    main()
