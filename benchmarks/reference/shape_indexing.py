"""Reference for shape_indexing_benchmark: PyTorch's own ops at the same shapes, inputs and thread counts.

    python benchmarks/reference/shape_indexing.py [group]      group: copies, scatter, masks, norm, train

Inputs use the same formulas as the C++ benchmark (values / spread there), and every op is called
through torch's allocating function, as ours is timed through the public API that allocates its
result. What is timed, op by op:

  flip, roll, repeat, tril          torch.flip / roll / Tensor.repeat / tril
  pad reflect / replicate           F.pad(mode=...)
  stack, arange                     torch.stack / arange
  select_scatter, slice_scatter     torch.select_scatter / slice_scatter
  sum_to_shape                      Tensor.sum_to_size (what autograd calls for broadcast gradients)
  index_select_backward             torch.zeros(...).index_add_(axis, index, grad)
                                    (what aten's index_select_backward does)
  gather_backward                   torch.zeros(...).scatter_add_(axis, index, grad)
  scatter, scatter_reduce           torch.scatter / scatter_reduce(include_self=True)
  index_put                         Tensor.index_put(accumulate=...)
  hardmax                           F.one_hot(argmax(dim)) moved to the axis, as float32 (torch has no
                                    hardmax op; this is the usual composition)
  masked_select, masked_scatter     torch.masked_select / Tensor.masked_scatter
  nonzero                           torch.nonzero
  group_norm, group_norm_backward   F.group_norm; aten.native_group_norm_backward (input gradient
                                    with weight/bias gradients, from saved mean/rstd)
  randperm                          torch.randperm (CPU, int64)
  copy (allocate and copy)          Tensor.clone (ours: copy), the floor of every allocating copy
  clip_grad_norm                    torch.nn.utils.clip_grad_norm_ (foreach, in place), with a max_norm
                                    0.1% below the previous call's so that every call scales
  xavier_uniform                    torch.nn.init.xavier_uniform_ on a preallocated tensor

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


def copies():
    rows, cols = 4096, 1024
    m = values(rows * cols, 1).reshape(rows, cols)
    m_bytes = 8.0 * rows * cols
    section("copy (allocate and copy) [shape]")
    sweep(f"{rows}x{cols}", m_bytes, lambda: m.clone())
    section("flip [shape, dims]")
    sweep(f"{rows}x{cols}/1", m_bytes, lambda: torch.flip(m, (1,)))
    sweep(f"{rows}x{cols}/0", m_bytes, lambda: torch.flip(m, (0,)))
    section("roll [shape, shift/dim]")
    sweep(f"{rows}x{cols}/7d1", m_bytes, lambda: torch.roll(m, 7, 1))
    sweep(f"{rows}x{cols}/-3d0", m_bytes, lambda: torch.roll(m, -3, 0))
    section("repeat [shape, repeats]")
    r = values(1024 * 1024, 2).reshape(1024, 1024)
    sweep("1024x1024/2x2", 4.0 * 5.0 * 1024 * 1024, lambda: r.repeat(2, 2))
    tok = values(64 * 1024, 3).reshape(64, 1, 1024)
    sweep("64x1x1024/1x64x1", 4.0 * 65.0 * 64 * 1024, lambda: tok.repeat(1, 64, 1))
    section("tril [batch x n x n]")
    sq = values(8 * 1024 * 1024, 4).reshape(8, 1024, 1024)
    sweep("8x1024x1024", 8.0 * 8 * 1024 * 1024, lambda: torch.tril(sq))
    n, c, h = 32, 64, 56
    act = values(n * c * h * h, 5).reshape(n, c, h, h)
    pad_bytes = 4.0 * n * c * (h * h + 58 * 58)
    section("pad reflect [shape, padding]")
    sweep("32x64x56x56/1111", pad_bytes, lambda: F.pad(act, (1, 1, 1, 1), mode="reflect"))
    section("pad replicate [shape, padding]")
    sweep("32x64x56x56/1111", pad_bytes, lambda: F.pad(act, (1, 1, 1, 1), mode="replicate"))
    section("stack [count x shape, axis]")
    pieces = [values(512 * 1024, 10 + i).reshape(512, 1024) for i in range(8)]
    sweep("8x512x1024/0", 8.0 * 8 * 512 * 1024, lambda: torch.stack(pieces, 0))
    sweep("8x512x1024/2", 8.0 * 8 * 512 * 1024, lambda: torch.stack(pieces, 2))
    section("select_scatter [shape, axis/index]")
    row_values = values(cols, 6)
    sweep(f"{rows}x{cols}/0i100", m_bytes, lambda: torch.select_scatter(m, row_values, 0, 100))
    section("slice_scatter [shape, axis/start:end:step]")
    half = values(rows * cols // 2, 7).reshape(rows, cols // 2)
    sweep(f"{rows}x{cols}/1s0:1024:2", m_bytes * 1.25,
          lambda: torch.slice_scatter(m, half, 1, 0, cols, 2))
    section("arange [n, dtype]")
    sweep("16777216/f32", 4.0 * (1 << 24), lambda: torch.arange(0, 1 << 24, dtype=torch.float32))
    sweep("16777216/i64", 8.0 * (1 << 24), lambda: torch.arange(0, 1 << 24, dtype=torch.int64))
    section("sum_to_shape [shape -> target]")
    wide = values(8192 * 768, 8).reshape(8192, 768)
    sweep("8192x768->768", 4.0 * 8192 * 768, lambda: wide.sum_to_size(768))
    tall = values(768 * 8192, 9).reshape(768, 8192)
    sweep("768x8192->768x1", 4.0 * 8192 * 768, lambda: tall.sum_to_size(768, 1))
    sweep("32x64x56x56->64x1x1", 4.0 * n * c * h * h, lambda: act.sum_to_size(64, 1, 1))


def scatters():
    section("index_select_backward [input, axis, count]")
    vocab, width, count = 50000, 256, 100000
    g = values(count * width, 1).reshape(count, width)
    idx = spread(count, vocab)
    sweep("50000x256/0/100000", 4.0 * (count * width + vocab * width) + 8.0 * count,
          lambda: torch.zeros(vocab, width).index_add_(0, idx, g))
    g2 = values(64 * 2000 * 64, 2).reshape(64, 2000, 64)
    idx2 = spread(2000, 1000)
    sweep("64x1000x64/1/2000", 4.0 * 64 * 64 * (2000 + 1000),
          lambda: torch.zeros(64, 1000, 64).index_add_(1, idx2, g2))
    section("gather_backward [input, axis, index]")
    gg = values(4096 * 256, 3).reshape(4096, 256)
    gidx = spread(4096 * 256, 1000).reshape(4096, 256)
    sweep("4096x1000/1/4096x256", 4.0 * 4096 * (1000 + 256) + 8.0 * 4096 * 256,
          lambda: torch.zeros(4096, 1000).scatter_add_(1, gidx, gg))
    rows, cols, picks = 4096, 1024, 256
    x = values(rows * cols, 4).reshape(rows, cols)
    src = values(rows * picks, 5).reshape(rows, picks)
    idx = spread(rows * picks, cols).reshape(rows, picks)
    work = 4.0 * (2 * rows * cols + rows * picks) + 8.0 * rows * picks
    label = "4096x1024/1/4096x256"
    section("scatter [input, axis, index]")
    sweep(label, work, lambda: torch.scatter(x, 1, idx, src))
    for name in ("sum", "mean", "amax"):
        section(f"scatter_reduce_{name} [input, axis, index]")
        sweep(label, work, lambda name=name: torch.scatter_reduce(x, 1, idx, src, name, include_self=True))
    section("index_put [input, count, accumulate]")
    n, width, count = 100000, 64, 400000
    table = values(n * width, 6).reshape(n, width)
    target = spread(count, n)
    vals = values(count * width, 7).reshape(count, width)
    work = 4.0 * (2 * n * width + count * width) + 8.0 * count
    sweep("100000x64/400000/acc", work, lambda: table.index_put((target,), vals, accumulate=True))
    sweep("100000x64/400000/set", work, lambda: table.index_put((target,), vals, accumulate=False))
    cache = values(32 * 4096 * 128, 8).reshape(32, 4096, 128)
    pos = torch.tensor([1000])
    kv = values(32 * 128, 9).reshape(32, 1, 128)
    everyone = torch.arange(32).reshape(32, 1)
    sweep("32x4096x128/32/set", 8.0 * 32 * 4096 * 128,
          lambda: cache.index_put((everyone, pos), kv, accumulate=False))
    section("hardmax [shape, axis]")
    logits = values(8192 * 1000, 10).reshape(8192, 1000)
    sweep("8192x1000/1", 8.0 * 8192 * 1000,
          lambda: F.one_hot(logits.argmax(1), 1000).to(torch.float32))
    mid = values(64 * 1000 * 64, 11).reshape(64, 1000, 64)
    sweep("64x1000x64/1", 8.0 * 64 * 1000 * 64,
          lambda: F.one_hot(mid.argmax(1), 1000).to(torch.float32).movedim(-1, 1).contiguous())


def masks():
    n = 1 << 24
    x = values(n, 1)
    i = np.arange(n, dtype=np.int64)
    mask = torch.from_numpy((i * 7 + i // 13) % 10 < 3)
    selected = int(mask.sum())
    source = values(selected, 2)
    label = "16777216/30%"
    section("masked_select [n, density]")
    sweep(label, 5.0 * n + 4.0 * selected, lambda: torch.masked_select(x, mask))
    section("masked_scatter [n, density]")
    sweep(label, 9.0 * n + 4.0 * selected, lambda: x.masked_scatter(mask, source))
    section("nonzero [shape, density]")
    m2 = mask.reshape(4096, 4096)
    sweep("4096x4096/30%", 1.0 * n + 16.0 * selected, lambda: torch.nonzero(m2))


def norms():
    cases = [(32, 64, 56, 32), (8, 256, 28, 32), (4, 512, 16, 32), (32, 64, 56, 64)]
    for backward in (False, True):
        section(("group_norm_backward" if backward else "group_norm") + " [n x c x h x w, groups]")
        for n, c, h, groups in cases:
            total = n * c * h * h
            x = values(total, 1).reshape(n, c, h, h)
            dy = values(total, 2).reshape(n, c, h, h)
            w, b = values(c, 3), values(c, 4)
            label = f"{n}x{c}x{h}x{h}/g{groups}"
            if backward:
                _, mean, rstd = aten.native_group_norm(x, w, b, n, c, h * h, groups, 1e-5)
                sweep(label, 12.0 * total,
                      lambda: aten.native_group_norm_backward(dy, x, mean, rstd, w, n, c, h * h, groups,
                                                              [True, True, True]))
            else:
                sweep(label, 8.0 * total, lambda: F.group_norm(x, groups, w, b, 1e-5))


def training():
    section("randperm [n]")
    for n in (1 << 16, 1 << 20, 1 << 24):
        sweep(str(n), 8.0 * n, lambda n=n: torch.randperm(n))
    section("clip_grad_norm [parameters x size]")
    params, elements = [], 0
    for i in range(10):
        size = (1 + i % 4) << 20
        elements += size
        p = torch.nn.Parameter(torch.zeros(size))
        p.grad = values(size, i)
        params.append(p)
    # As in the C++ benchmark: every call gets a max_norm 0.1% below the previous one, so each call
    # computes the norm and scales the gradients in place (torch always scales in place).
    state = {"max_norm": 0.999 * float(torch.nn.utils.clip_grad_norm_(params, 1e30))}

    def clip():
        total = torch.nn.utils.clip_grad_norm_(params, state["max_norm"])
        state["max_norm"] *= 0.999
        return total
    sweep("10x2.5M", 12.0 * elements, clip)
    section("xavier_uniform [shape]")
    weight = torch.empty(4096, 4096)
    sweep("4096x4096", 4.0 * 4096 * 4096, lambda: torch.nn.init.xavier_uniform_(weight))


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    header("torch shape, indexing, scatter, normalization and training ops, float32")
    with torch.no_grad():
        for name, group in (("copies", copies), ("scatter", scatters), ("masks", masks), ("norm", norms),
                            ("train", training)):
            if not only or only == name:
                group()


if __name__ == "__main__":
    main()
