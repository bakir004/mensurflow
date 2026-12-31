"""Runs each example in C++ and in Python and checks that both print the same results.

    uv run client/compare.py                              every example, each on its best device
    uv run client/compare.py power_iteration --device cpu
    uv run client/compare.py --bin-dir build/client       where the C++ executables are

Exits with 1 if any value differs by more than the tolerance (the same test as numpy.isclose).
"""
import argparse
import json
import math
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
RTOL = 1e-4
ATOL = 1e-5


def examples():
    return sorted(p.stem for p in HERE.glob("*.py") if p.stem != "compare")


def run(command):
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"{' '.join(map(str, command))} failed:\n{done.stderr}")
    return json.loads(done.stdout)


def as_list(value):
    return value if isinstance(value, list) else [value]


def close(a, b):
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= ATOL + RTOL * abs(b)


def compare(name, ours, torch):
    print(f"{name}: ours on {ours['device']}, PyTorch on {torch['device']}")
    ok = True
    for key in sorted(ours["results"].keys() | torch["results"].keys()):
        if key not in ours["results"] or key not in torch["results"]:
            print(f"  {key:16} missing on one side")
            ok = False
            continue
        a = as_list(ours["results"][key])
        b = as_list(torch["results"][key])
        if len(a) != len(b):
            print(f"  {key:16} {len(a)} values against {len(b)}")
            ok = False
            continue
        worst = max((abs(x - y) for x, y in zip(a, b)), default=0.0)
        good = all(close(x, y) for x, y in zip(a, b))
        ok = ok and good
        print(f"  {key:16} max |diff| {worst:.3g}  {'ok' if good else 'DIFFERENT'}")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("programs", nargs="*", help="example names (default: all)")
    parser.add_argument("--device", help="cpu, cuda, metal; the same vendor on both sides")
    parser.add_argument("--bin-dir", default="build/client", help="where the C++ executables are")
    args = parser.parse_args()

    device_args = ["--device", args.device] if args.device else []
    all_ok = True
    for name in args.programs or examples():
        ours = run([pathlib.Path(args.bin_dir) / name, *device_args])
        torch = run([sys.executable, HERE / f"{name}.py", *device_args])
        all_ok = compare(name, ours, torch) and all_ok
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
