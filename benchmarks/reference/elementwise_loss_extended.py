"""PyTorch reference rows for the extended elementwise cutoff and softmax/loss benchmarks."""

import argparse
import math
import os

import numpy as np
try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

from common import header, measure, row, settle, thread_counts

aten = torch.ops.aten if torch is not None else None
UNARY = "erf floor ceil round trunc sign log1p expm1 log2 log10 tan sinh cosh asin acos atan asinh acosh atanh".split()
BINARY = "atan2 remainder fmod floor_div".split()
PREDICATES = ("isnan", "isinf")
LOGICAL = ("logical_and", "logical_or", "logical_xor", "logical_not")
ACTIVATIONS = ("hardswish", "hardsigmoid", "relu6", "hardtanh", "prelu", "squared_relu")
ELEMENTWISE = (*UNARY, *BINARY, *PREDICATES, *LOGICAL, "add_n", "bucketize", "searchsorted",
               *ACTIVATIONS)
LOSSES = ("huber_loss", "smooth_l1_loss", "kl_div", "nll_loss", "cross_entropy_smoothing", "accuracy")
DEFAULT_SIZES = (1024, 32768, 1048576)
NUMPY_NAMES = {"asin": "arcsin", "acos": "arccos", "atan": "arctan", "asinh": "arcsinh",
               "acosh": "arccosh", "atanh": "arctanh", "atan2": "arctan2", "floor_div": "floor_divide"}


def elementwise_case(name, n):
    i = torch.arange(n)
    x = (i % 13).float() / 8 - 0.75
    y = (i % 17).float() / 8 - 1
    out = torch.empty_like(x)

    if name in ("log2", "log10", "acosh"):
        x = x.abs() + (1.25 if name == "acosh" else 0.25)
    if name in ("remainder", "fmod", "floor_div"):
        y += 0.0625

    if name in UNARY or name in BINARY:
        op_name = "floor_divide" if name == "floor_div" else name
        op = getattr(torch, op_name)
        args = (x, y) if name in BINARY else (x,)
        run = lambda: op(*args, out=out)
        if name == "erf":
            expected = np.array([math.erf(float(value)) for value in x[:13]], dtype=np.float32)
            expected = np.resize(expected, n)
        else:
            np_name = NUMPY_NAMES.get(name, op_name)
            expected = getattr(np, np_name)(*(a.double().numpy() for a in args)).astype(np.float32)
        return run, expected, 12 * n if name in BINARY else 8 * n

    if name in PREDICATES:
        op = getattr(torch, name)
        out = torch.empty(n, dtype=torch.bool)
        aten_op = getattr(getattr(aten, name), "out", None)
        if aten_op is not None:
            run = lambda: aten_op(x, out=out)
        else:
            run = lambda: op(x)
        return run, getattr(np, name)(x.numpy()), 5 * n

    if name in LOGICAL:
        a, b = i % 5 < 2, i % 7 < 3
        out = torch.empty(n, dtype=torch.bool)
        op = getattr(torch, name)
        args = (a,) if name == "logical_not" else (a, b)
        return (lambda: op(*args, out=out),
                getattr(np, name)(*(a.numpy() for a in args)), (len(args) + 1) * n)

    if name == "add_n":
        return lambda: torch.add(x, y, out=out), x.numpy() + y.numpy(), 12 * n
    if name in ("bucketize", "searchsorted"):
        bins = (torch.arange(64).float() - 32) / 32
        out = torch.empty(n, dtype=torch.int64)
        if name == "bucketize":
            run = lambda: torch.bucketize(x, bins, out=out)
        else:
            run = lambda: torch.searchsorted(bins, x, out=out)
        return run, np.searchsorted(bins.numpy(), x.numpy()), 12 * n + 4 * bins.numel()

    values = x.numpy()
    if name == "hardswish":
        run = lambda: aten.hardswish.out(x, out=out)
        expected = values * np.clip(values + 3, 0, 6) / 6
    elif name == "hardsigmoid":
        run = lambda: aten.hardsigmoid.out(x, out=out)
        expected = np.clip(values + 3, 0, 6) / 6
    elif name == "hardtanh" or name == "relu6":
        lo, hi = (-1, 1) if name == "hardtanh" else (0, 6)
        run = lambda: aten.hardtanh.out(x, lo, hi, out=out)
        expected = np.clip(values, lo, hi)
    elif name == "prelu":
        weight = torch.tensor([0.25], dtype=torch.float32)
        run = lambda: F.prelu(x, weight)
        expected = np.maximum(values, 0) + 0.25 * np.minimum(values, 0)
    else:
        run = lambda: torch.clamp_min(x, 0, out=out).square_()
        expected = np.square(np.maximum(values, 0))
    return run, expected, 8 * n + (4 if name == "prelu" else 0)


def loss_case(name, n):
    i = torch.arange(n)
    x = (i % 13).float() / 8 - 0.75
    target = (i % 17).float() / 16
    values, targets = x.double().numpy(), target.double().numpy()
    error = np.abs(values - targets)
    size = str(n)
    bandwidth = 8 * n + 4
    out = torch.empty(())
    if name == "huber_loss":
        run = lambda: aten.huber_loss.out(x, target, 1, 1.0, out=out)
        expected = np.where(error < 1, 0.5 * error**2, error - 0.5).mean()
    elif name == "smooth_l1_loss":
        run = lambda: aten.smooth_l1_loss.out(x, target, 1, 0.5, out=out)
        expected = np.where(error < 0.5, error**2, error - 0.25).mean()
    elif name == "kl_div":
        run = lambda: aten.kl_div(x, target, 1, log_target=False)
        expected = (targets * (np.log(np.where(targets > 0, targets, 1)) - values)).mean()
    else:
        classes = 32
        rows = n // classes
        x = x.reshape(rows, classes)
        labels = (torch.arange(rows) * 13 + 5) % classes
        size = f"{rows}x{classes}"
        bandwidth = 4 * n + 8 * rows + 4
        values = values.reshape(rows, classes)
        log_probs = values - np.logaddexp.reduce(values, axis=1, keepdims=True)
        nll = -log_probs[np.arange(rows), labels.numpy()]
        if name == "nll_loss":
            input_log = torch.log_softmax(x, dim=1)
            weight = torch.empty(())
            run = lambda: aten.nll_loss_forward.output(
                input_log, labels, None, 1, -100, output=out, total_weight=weight)[0]
            expected = nll.mean()
            bandwidth = 12 * rows + 4
        elif name == "cross_entropy_smoothing":
            run = lambda: F.cross_entropy(x, labels, label_smoothing=0.2)
            expected = (0.8 * nll - 0.2 * log_probs.mean(axis=1)).mean()
        else:
            run = lambda: (x.argmax(dim=1) == labels).float().mean()
            expected = (values.argmax(axis=1) == labels.numpy()).mean()
    return size, run, expected, bandwidth


def numpy_elementwise_case(name, n):
    i = np.arange(n)
    x = (i % 13).astype(np.float32) / 8 - 0.75
    y = (i % 17).astype(np.float32) / 8 - 1
    out = np.empty_like(x)
    if name in ("log2", "log10", "acosh"):
        x = np.abs(x) + (1.25 if name == "acosh" else 0.25)
    if name in ("remainder", "fmod", "floor_div"):
        y += 0.0625
    if name == "erf":
        return lambda: np.fromiter(map(math.erf, x), dtype=np.float32, count=n), 8 * n
    if name in UNARY or name in BINARY:
        op = getattr(np, NUMPY_NAMES.get(name, name))
        args = (x, y) if name in BINARY else (x,)
        return lambda: op(*args, out=out), 4 * n * (len(args) + 1)
    if name in PREDICATES:
        mask = np.empty(n, dtype=np.bool_)
        return lambda: getattr(np, name)(x, out=mask), 5 * n
    if name in LOGICAL:
        a, b = i % 5 < 2, i % 7 < 3
        args = (a,) if name == "logical_not" else (a, b)
        mask = np.empty_like(a)
        return lambda: getattr(np, name)(*args, out=mask), (len(args) + 1) * n
    if name == "add_n":
        return lambda: np.add(x, y, out=out), 12 * n
    if name in ("bucketize", "searchsorted"):
        bounds = (np.arange(64, dtype=np.float32) - 32) / 32
        return lambda: np.searchsorted(bounds, x), 12 * n + 4 * bounds.size
    if name in ("hardswish", "hardsigmoid"):
        def run():
            np.add(x, 3, out=out)
            np.clip(out, 0, 6, out=out)
            if name == "hardswish":
                np.multiply(out, x, out=out)
            return np.divide(out, 6, out=out)
        return run, 8 * n
    if name in ("relu6", "hardtanh"):
        lo, hi = (0, 6) if name == "relu6" else (-1, 1)
        return lambda: np.clip(x, lo, hi, out=out), 8 * n
    if name == "prelu":
        return lambda: np.where(x > 0, x, x * np.float32(0.25)), 8 * n + 4
    return lambda: np.square(np.maximum(x, 0, out=out), out=out), 8 * n


def numpy_loss_case(name, n):
    i = np.arange(n)
    x = (i % 13).astype(np.float32) / 8 - 0.75
    y = (i % 17).astype(np.float32) / 16
    if name == "huber_loss":
        def run():
            e = np.abs(x - y)
            return np.where(e < 1, 0.5 * e**2, e - 0.5).mean()
        return str(n), run, 8 * n + 4
    if name == "smooth_l1_loss":
        def run():
            e = np.abs(x - y)
            return np.where(e < 0.5, e**2, e - 0.25).mean()
        return str(n), run, 8 * n + 4
    if name == "kl_div":
        def run():
            log_y = np.log(np.where(y > 0, y, 1))
            return (y * (log_y - x)).mean()
        return str(n), run, 8 * n + 4

    classes = 32
    rows = n // classes
    x = x.reshape(rows, classes)
    row_index = np.arange(rows)
    labels = (row_index * 13 + 5) % classes
    size = f"{rows}x{classes}"
    work = 4 * n + 8 * rows + 4

    def log_softmax():
        centered = x - x.max(axis=1, keepdims=True)
        return centered - np.log(np.exp(centered).sum(axis=1, keepdims=True))

    if name == "nll_loss":
        log_probs = log_softmax()
        return size, lambda: -log_probs[row_index, labels].mean(), 12 * rows + 4
    if name == "cross_entropy_smoothing":
        def run():
            log_probs = log_softmax()
            return (-0.8 * log_probs[row_index, labels] - 0.2 * log_probs.mean(axis=1)).mean()
        return size, run, work
    return size, lambda: (x.argmax(axis=1) == labels).mean(), work


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("elementwise", "loss"))
    parser.add_argument("--cases", help="comma-separated operation names")
    parser.add_argument("--sizes", default=",".join(map(str, DEFAULT_SIZES)))
    parser.add_argument("--threads", default=",".join(map(str, thread_counts(os.cpu_count()))))
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--numpy", action="store_true", help="single-thread fallback without PyTorch")
    args = parser.parse_args()
    available = ELEMENTWISE if args.family == "elementwise" else LOSSES
    names = args.cases.split(",") if args.cases else list(available)
    sizes = list(map(int, args.sizes.split(",")))
    threads = list(map(int, args.threads.split(",")))
    if any(name not in available for name in names):
        parser.error("unknown case for selected family")
    if any(n < 1 or (args.family == "loss" and n % 32 != 0) for n in sizes):
        parser.error("sizes must be positive and divisible by 32 for the loss family")
    if any(t < 1 for t in threads):
        parser.error("thread counts must be positive")
    if args.reverse:
        names.reverse()
        sizes.reverse()
        threads.reverse()

    if args.numpy:
        print(f"== NumPy {np.__version__} extended {args.family} CPU reference ==")
        for name in names:
            print(f"\n-- {name}", flush=True)
            for n in sizes:
                if args.family == "elementwise":
                    run, bandwidth = numpy_elementwise_case(name, n)
                    size = str(n)
                else:
                    size, run, bandwidth = numpy_loss_case(name, n)
                settle()
                row(size, "math.erf" if name == "erf" else "numpy", 1, measure(run), bandwidth)
                print(end="", flush=True)
        return
    if torch is None:
        parser.error("PyTorch unavailable, use --numpy for the single-thread reference")
    header(f"PyTorch extended {args.family} CPU reference")
    print(torch.__config__.show())
    for name in names:
        print(f"\n-- {name}", flush=True)
        for n in sizes:
            if args.family == "elementwise":
                run, expected, bandwidth = elementwise_case(name, n)
                size = str(n)
            else:
                size, run, expected, bandwidth = loss_case(name, n)
            for count in threads:
                torch.set_num_threads(count)
                np.testing.assert_allclose(run().numpy(), expected, rtol=3e-6, atol=5e-7)
                settle()
                row(size, "torch", count, measure(run), bandwidth)
                print(end="", flush=True)


if __name__ == "__main__":
    main()
