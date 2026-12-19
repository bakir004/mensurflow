"""Reference for shape_nd_benchmark: PyTorch at the same shapes, inputs and thread counts.

    python benchmarks/reference/shape_nd.py [group]   group: nd, strided, bitcast, space, sequence,
                                                      unique, activation

Inputs use the same formulas as the C++ benchmark (values / spread there), and every op is called
through torch's allocating function, as ours is timed through the public API that allocates its
result. What is timed, op by op (torch has no gather_nd, scatter_nd, space_to_batch or
reverse_sequence; those rows are the usual torch composition):

  gather_nd                        advanced indexing x[t0] / x[t0, t1] (what gather_nd is in torch)
  scatter_nd                       Tensor.index_put((t0,), updates, accumulate=...)
  as_strided + contiguous          Tensor.as_strided(...).contiguous()
  as_strided backward              autograd: sum(x.as_strided(...) * w).backward(), x.grad
  bitcast                          Tensor.view(torch.int32).clone() (view alone copies nothing)
  depth_to_space crd / dcr         F.pixel_shuffle / ONNX's reshape-permute-reshape
  space_to_depth crd / dcr         F.pixel_unshuffle / ONNX's reshape-permute-reshape
  space_to_batch, batch_to_space   TensorFlow's definition: F.pad, reshape, permute, reshape
  reverse_sequence                 the source index where(t < len, len - 1 - t, t) built in the
                                   call, then Tensor.gather along the sequence axis
  unique                           torch.unique(sorted=True, return_inverse=True, return_counts=True)
  *_backward                       aten.leaky_relu_backward / elu_backward / softplus_backward

Rates use the same byte counts as the C++ benchmark.
"""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from common import header, measure, row, settle, thread_counts

aten = torch.ops.aten


def values(n, seed):
    i = np.arange(n, dtype=np.int64)
    return torch.from_numpy((((i * 37 + seed * 101) % 97) - 48).astype(np.float32) / 12.0)


def spread(n, size):
    j = np.arange(n, dtype=np.int64)
    return torch.from_numpy((j * 7919 + j // 5) % size)


def sweep(label, work, run):
    for threads in thread_counts(os.cpu_count()):
        torch.set_num_threads(threads)
        run()
        settle()
        row(label, "torch", threads, measure(run), work)
    torch.set_num_threads(os.cpu_count())
    print()


def section(title):
    print(f"\n-- {title}")


def nd():
    rows, width, count = 100000, 64, 400000
    x = values(rows * width, 1).reshape(rows, width)
    t0 = spread(count, rows)
    updates = values(count * width, 2).reshape(count, width)
    section("gather_nd [input, tuples]")
    sweep("100000x64/400000x1", 4.0 * 2 * count * width + 8.0 * count, lambda: x[t0])
    cube = values(64 * 512 * 128, 3).reshape(64, 512, 128)
    j = torch.arange(32768)
    p0, p1 = (j * 7919) % 64, (j * 31 + j // 7) % 512
    sweep("64x512x128/32768x2", 4.0 * 2 * 32768 * 128 + 16.0 * 32768, lambda: cube[p0, p1])
    work = 4.0 * (2 * rows * width + count * width) + 8.0 * count
    section("scatter_nd [input, tuples, accumulate]")
    sweep("100000x64/400000x1/set", work, lambda: x.index_put((t0,), updates, accumulate=False))
    sweep("100000x64/400000x1/add", work, lambda: x.index_put((t0,), updates, accumulate=True))


def strided():
    n, size, step = 1 << 23, 64, 32
    windows = (n - size) // step + 1
    x = values(n, 4)
    section("as_strided + contiguous [n, window/step]")
    sweep("8388608/64s32", 4.0 * 2 * windows * size,
          lambda: x.as_strided((windows, size), (step, 1)).contiguous())
    w = values(windows * size, 5).reshape(windows, size)

    def backward():
        with torch.enable_grad():
            leaf = x.clone().requires_grad_()
            (leaf.as_strided((windows, size), (step, 1)) * w).sum().backward()
            return leaf.grad
    section("as_strided backward [n, window/step]")
    sweep("8388608/64s32", 4.0 * (2 * windows * size + n), backward)


def bitcast():
    n = 1 << 24
    x = values(n, 6)
    section("bitcast [n, dtypes]")
    sweep("16777216/f32-i32", 8.0 * n, lambda: x.view(torch.int32).clone())


def space():
    d = values(8 * 256 * 64 * 64, 7).reshape(8, 256, 64, 64)
    s = values(8 * 256 * 64 * 64, 8).reshape(8, 64, 128, 128)
    work = 8.0 * 8 * 256 * 64 * 64
    section("depth_to_space_crd [shape, block]")
    sweep("8x256x64x64/2", work, lambda: F.pixel_shuffle(d, 2))
    section("space_to_depth_crd [shape, block]")
    sweep("8x64x128x128/2", work, lambda: F.pixel_unshuffle(s, 2))
    section("depth_to_space_dcr [shape, block]")
    sweep("8x256x64x64/2", work,
          lambda: d.reshape(8, 2, 2, 64, 64, 64).permute(0, 3, 4, 1, 5, 2).reshape(8, 64, 128, 128))
    section("space_to_depth_dcr [shape, block]")
    sweep("8x64x128x128/2", work,
          lambda: s.reshape(8, 64, 64, 2, 64, 2).permute(0, 3, 5, 1, 2, 4).reshape(8, 256, 64, 64))
    act = values(8 * 64 * 112 * 112, 9).reshape(8, 64, 112, 112)
    act_bytes = 8.0 * 8 * 64 * 112 * 112
    section("space_to_batch [shape, block, layout]")
    sweep("8x64x112x112/2x2/nchw", act_bytes,
          lambda: act.reshape(8, 64, 56, 2, 56, 2).permute(3, 5, 0, 1, 2, 4).reshape(32, 64, 56, 56))
    nhwc = values(8 * 112 * 112 * 64, 10).reshape(8, 112, 112, 64)
    sweep("8x112x112x64/2x2p1/nhwc", 4.0 * (8.0 * 112 * 112 * 64 + 32.0 * 57 * 57 * 64),
          lambda: F.pad(nhwc, (0, 0, 1, 1, 1, 1)).reshape(8, 57, 2, 57, 2, 64)
          .permute(2, 4, 0, 1, 3, 5).reshape(32, 57, 57, 64))
    blocked = values(32 * 64 * 56 * 56, 11).reshape(32, 64, 56, 56)
    section("batch_to_space [shape, block, layout]")
    sweep("32x64x56x56/2x2/nchw", act_bytes,
          lambda: blocked.reshape(2, 2, 8, 64, 56, 56).permute(2, 3, 4, 0, 5, 1).reshape(8, 64, 112, 112))


def sequence():
    t, b, f = 512, 64, 256
    x = values(t * b * f, 12).reshape(t, b, f)
    lens = torch.tensor([t - j * 7 for j in range(b)], dtype=torch.int64)

    def time_major():
        steps = torch.arange(t).unsqueeze(1)
        source = torch.where(steps < lens, lens - 1 - steps, steps)
        return x.gather(0, source.unsqueeze(2).expand(t, b, f))
    section("reverse_sequence [shape, layout]")
    sweep("512x64x256/tbf", 8.0 * t * b * f, time_major)
    xb = values(t * b * f, 13).reshape(b, t, f)

    def batch_major():
        steps = torch.arange(t).unsqueeze(0)
        source = torch.where(steps < lens.unsqueeze(1), lens.unsqueeze(1) - 1 - steps, steps)
        return xb.gather(1, source.unsqueeze(2).expand(b, t, f))
    sweep("64x512x256/btf", 8.0 * t * b * f, batch_major)


def unique():
    section("unique [n, distinct]")
    for n, distinct in ((1 << 20, 1000), (1 << 24, 65536)):
        i = np.arange(n, dtype=np.int64)
        x = torch.from_numpy(((i * 7919) % distinct).astype(np.float32) / 16.0)
        sweep(f"{n}/{distinct}", 12.0 * n + 12.0 * distinct,
              lambda x=x: torch.unique(x, sorted=True, return_inverse=True, return_counts=True))


def activation():
    n = 1 << 24
    x, g = values(n, 14), values(n, 15)
    section("leaky_relu_backward [n]")
    sweep("16777216", 12.0 * n, lambda: aten.leaky_relu_backward(g, x, 0.01, False))
    section("elu_backward [n]")
    sweep("16777216", 12.0 * n, lambda: aten.elu_backward(g, 1.0, 1, 1, False, x))
    section("softplus_backward [n]")
    sweep("16777216", 12.0 * n, lambda: aten.softplus_backward(g, x, 1.0, 20.0))


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    header("torch shape, indexing and activation-backward ops of the 2026-12-01 plan, float32")
    with torch.no_grad():
        for name, group in (("nd", nd), ("strided", strided), ("bitcast", bitcast), ("space", space),
                            ("sequence", sequence), ("unique", unique), ("activation", activation)):
            if not only or only == name:
                group()


if __name__ == "__main__":
    main()
