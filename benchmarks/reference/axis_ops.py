"""Reference for axis_ops_benchmark: PyTorch's sum of squares (torch.linalg.vector_norm ** 2 is
not the same work, so x.square().sum(dim) is timed as PyTorch users write it), torch.any,
torch.logsumexp, torch.cumsum, torch.linalg.vector_norm (p = 1, 2), F.normalize, torch.sort and
the segment reductions (torch.Tensor.index_add_ for sum, scatter_reduce "amax" for max), plus
einsum and cdist-style pairwise distances, at the same shapes and thread counts as our benchmark.

    python benchmarks/reference/axis_ops.py [--threads=1,6,12,24] [--only=name]

Rate is GB/s of the input read (plus the output written when it has the input's size) as in our
table; einsum and pairwise rows are GFLOP/s.
"""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from common import header, measure, row, settle, thread_counts

REDUCTIONS = [
    ("[6272,768] axis 1 (layer)", (6272, 768), 1),
    ("[100352,64] axis 0 (channel stats)", (100352, 64), 0),
    ("[256,32000] axis 1 (vocab logits)", (256, 32000), 1),
    ("vector 2^24", (1 << 24,), 0),
]

SORTS = [
    ("top-p [64,32000] axis 1 descending", (64, 32000), 1, True),
    ("rows [4096,128] axis 1", (4096, 128), 1, False),
    ("vector 2^22", (1 << 22,), 0, False),
]

SEGMENTS = [
    ("graph messages 1M x 16 -> 100k nodes", 1 << 20, 16, 100000),
    ("pooling 100k x 64 -> 1000 graphs", 100000, 64, 1000),
    ("few segments 1M x 4 -> 8", 1 << 20, 4, 8),
]


def fill_a(n):
    """bench::fill_a: (i % 13) / 8 - 0.75."""
    return ((np.arange(n) % 13) / 8.0 - 0.75).astype(np.float32)


def main():
    counts, only = None, ""
    for arg in sys.argv[1:]:
        key, _, value = arg.lstrip("-").partition("=")
        if key == "threads":
            counts = [int(v) for v in value.split(",")]
        elif key == "only":
            only = value
    counts = counts or thread_counts(os.cpu_count())
    header("PyTorch reductions, cumsum, norms, normalize, sort, segment reductions, float32")

    for name, shape, axis in REDUCTIONS:
        if only and only not in name:
            continue
        n = int(np.prod(shape))
        x = torch.from_numpy(fill_a(n).reshape(shape))
        print(f"== reductions {name} ==")
        for threads in counts:
            torch.set_num_threads(threads)
            ops = [
                ("sum_of_squares", lambda: x.square().sum(dim=axis), 4.0 * n),
                ("norm p=2", lambda: torch.linalg.vector_norm(x, 2, dim=axis), 4.0 * n),
                ("norm p=1", lambda: torch.linalg.vector_norm(x, 1, dim=axis), 4.0 * n),
                ("logsumexp", lambda: torch.logsumexp(x, dim=axis), 4.0 * n),
                ("any", lambda: torch.any(x, dim=axis), 4.0 * n),
                ("cumsum", lambda: torch.cumsum(x, dim=axis), 8.0 * n),
                ("normalize p=2", lambda: F.normalize(x, p=2.0, dim=axis), 8.0 * n),
            ]
            for label, run, work in ops:
                settle()
                row(label, "torch", threads, measure(run), work)
        print()

    for name, shape, axis, descending in SORTS:
        if only and only not in "sort " + name:
            continue
        n = int(np.prod(shape))
        k = np.arange(n, dtype=np.uint64)
        x_np = (((k * 2654435761) % 1000003) / 1000003.0 * 20.0 - 10.0).astype(np.float32)
        x = torch.from_numpy(x_np.reshape(shape))
        print(f"== sort {name} ==")
        for threads in counts:
            torch.set_num_threads(threads)
            settle()
            row("sort", "torch stable", threads,
                measure(lambda: torch.sort(x, dim=axis, descending=descending, stable=True)),
                16.0 * n)
        settle()
        row("sort", "numpy stable", 1,
            measure(lambda: np.argsort(x_np.reshape(shape), axis=axis, kind="stable")), 16.0 * n)
        print()

    for name, rows, inner, segments in SEGMENTS:
        if only and only not in "segment " + name:
            continue
        data = torch.from_numpy(fill_a(rows * inner).reshape(rows, inner))
        state = 12345
        ids_np = np.empty(rows, dtype=np.int64)
        for r in range(rows):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            ids_np[r] = (state >> 8) % segments
        ids = torch.from_numpy(ids_np)
        out = torch.zeros(segments, inner)
        print(f"== segment {name} ==")
        for threads in counts:
            torch.set_num_threads(threads)
            settle()
            row("unsorted_segment_sum", "torch index_add_", threads,
                measure(lambda: out.zero_().index_add_(0, ids, data)), 4.0 * rows * inner + 8.0 * rows)
            index = ids.view(-1, 1).expand(rows, inner)
            settle()
            row("unsorted_segment_max", "torch scatter_reduce amax", threads,
                measure(lambda: torch.zeros(segments, inner).scatter_reduce_(
                    0, index, data, reduce="amax", include_self=False)),
                4.0 * rows * inner + 8.0 * rows)
        print()

    if not only or "einsum" in only or "pairwise" in only:
        torch.set_num_threads(counts[-1])
        q = torch.full((8, 12, 256, 64), 0.5)
        work = 2.0 * 8 * 12 * 256 * 256 * 64
        print("== einsum and pairwise ==")
        settle()
        row("bhqd,bhkd->bhqk", "torch.einsum", counts[-1],
            measure(lambda: torch.einsum("bhqd,bhkd->bhqk", q, q)), work)
        x = torch.full((4096, 128), 0.25)
        y = torch.full((1024, 128), 0.5)
        settle()
        row("4096x1024 d=128", "torch.cdist ** 2", counts[-1],
            measure(lambda: torch.cdist(x, y) ** 2), 2.0 * 4096 * 1024 * 128)


if __name__ == "__main__":
    main()
