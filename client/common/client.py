"""Shared helpers for the PyTorch example programs.

The same inputs as client.hpp, bit for bit, and results printed as one JSON object so compare.py can
check them against the C++ version.
"""
import argparse
import json

import torch


class Rng:
    """xorshift32, the same generator as client.hpp. The seed must not be 0."""

    def __init__(self, seed):
        self.state = seed


def _uniform(rng, count, scale):
    # The top 24 bits as k / 2^23 - 1, in [-1, 1). Exact in float64, and exactly representable in
    # float32, so the tensor gets the same values as in C++. scale must be a power of two.
    out = []
    x = rng.state
    for _ in range(count):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        out.append(((x >> 8) / 8388608.0 - 1.0) * scale)
    rng.state = x
    return out


def device():
    """The device from --device (cpu, cuda[:i], metal), or the best one: cuda, then mps, then cpu."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--device")
    args, _ = parser.parse_known_args()
    name = args.device
    if name is None:
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name.startswith("vulkan"):
        raise SystemExit("PyTorch has no Vulkan backend: compare vulkan runs against our own cpu results")
    if name.startswith("metal"):
        return torch.device("mps")
    if name == "cuda":
        return torch.device("cuda:0")
    return torch.device(name)


def random_tensor(rng, shape, dev, scale=1.0):
    """A float32 tensor of uniform values. Draw tensors in the same order as the C++ version."""
    count = 1
    for size in shape:
        count *= size
    data = _uniform(rng, count, scale)
    return torch.tensor(data, dtype=torch.float32).reshape(shape).to(dev)


def values(t):
    """Every value, in row-major order."""
    return [float(v) for v in t.detach().reshape(-1).cpu().tolist()]


def head(t, count):
    """The first `count` values, in row-major order."""
    return values(t)[:count]


def total(t):
    """The sum of every value, added in row-major order in double precision (as in client.hpp)."""
    s = 0.0
    for v in values(t):
        s += v
    return s


def report(program, dev, **fields):
    """Prints {"program": ..., "device": ..., "results": {...}} on one line, like client::report."""
    results = {}
    for key, value in fields.items():
        if isinstance(value, (list, tuple)):
            results[key] = [float(v) for v in value]
        else:
            results[key] = float(value)
    print(json.dumps({"program": program, "device": str(dev), "results": results}))
