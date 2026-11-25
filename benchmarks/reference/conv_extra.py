"""Reference for conv_extra_benchmark: torch.nn.functional conv2d with groups and dilation (forward
and both gradients through autograd), conv1d, conv_transpose2d, adaptive_avg_pool2d,
adaptive_max_pool2d (global), and interpolate (nearest, bilinear), at the same layers and thread
counts as our benchmark.

    python benchmarks/reference/conv_extra.py [--threads=1,6,12,24] [--only=name]

Convolutions are GFLOP/s (2 * multiply-adds); pooling and upsampling GB/s of the input read plus
the output written, as in our table.
"""

import os
import sys

import torch
import torch.nn.functional as F

from common import header, measure, row, settle, thread_counts

# name, (n, c_in, h, w, c_out, k, stride, pad, dilation, groups)
CONVS = [
    ("MobileNetV2 dw 144x56x56 b32", (32, 144, 56, 56, 144, 3, 1, 1, 1, 144)),
    ("MobileNetV2 dw 96x112x112 s2 b32", (32, 96, 112, 112, 96, 3, 2, 1, 1, 96)),
    ("MobileNetV2 dw 384x14x14 b32", (32, 384, 14, 14, 384, 3, 1, 1, 1, 384)),
    ("MobileNetV2 dw 144x56x56 b1", (1, 144, 56, 56, 144, 3, 1, 1, 1, 144)),
    ("ResNeXt g32 128x56x56 b8", (8, 128, 56, 56, 128, 3, 1, 1, 1, 32)),
    ("ResNeXt g32 256x28x28 b1", (1, 256, 28, 28, 256, 3, 1, 1, 1, 32)),
    ("DeepLab d6 256x33x33 b4", (4, 256, 33, 33, 256, 3, 1, 6, 6, 1)),
    ("dilated d2 64x56x56 b8", (8, 64, 56, 56, 64, 3, 1, 2, 2, 1)),
]

POOLS = [
    ("ResNet head 2048x7x7 -> 1x1 b32", (32, 2048, 7, 7), (1, 1)),
    ("VGG adaptive 512x14x14 -> 7x7 b32", (32, 512, 14, 14), (7, 7)),
    ("adaptive 256x13x13 -> 6x6 b32", (32, 256, 13, 13), (6, 6)),
]

UPS = [
    ("FPN 2x 256x64x64 b8", (8, 256, 64, 64), (128, 128)),
    ("segmentation 4x 21x64x64 b8", (8, 21, 64, 64), (256, 256)),
    ("U-Net 2x 64x128x128 b4", (4, 64, 128, 128), (256, 256)),
]


def main():
    counts, only = None, ""
    for arg in sys.argv[1:]:
        key, _, value = arg.lstrip("-").partition("=")
        if key == "threads":
            counts = [int(v) for v in value.split(",")]
        elif key == "only":
            only = value
    counts = counts or thread_counts(os.cpu_count())
    header("PyTorch grouped / dilated conv2d, conv1d, conv_transpose2d, pooling, upsampling")

    for name, (n, c_in, h, w, c_out, k, stride, pad, dil, groups) in CONVS:
        if only and only not in name:
            continue
        x = torch.full((n, c_in, h, w), 0.5, requires_grad=True)
        weight = torch.full((c_out, c_in // groups, k, k), 0.01, requires_grad=True)
        y = F.conv2d(x, weight, None, stride, pad, dil, groups)
        flops = 2.0 * y.numel() * (c_in // groups) * k * k
        g = torch.ones_like(y)
        print(f"== conv2d {name} ==")
        for threads in counts:
            torch.set_num_threads(threads)
            with torch.no_grad():
                settle()
                row("forward", "torch", threads,
                    measure(lambda: F.conv2d(x, weight, None, stride, pad, dil, groups)), flops)
            settle()
            row("backward data", "torch autograd", threads,
                measure(lambda: torch.autograd.grad(y, x, g, retain_graph=True)), flops)
            settle()
            row("backward weight", "torch autograd", threads,
                measure(lambda: torch.autograd.grad(y, weight, g, retain_graph=True)), flops)
        print()

    ops = [
        ("conv1d Whisper 80>384 k3 L3000 b8", 2.0 * 8 * 384 * 3000 * 80 * 3,
         (torch.full((8, 80, 3000), 0.5), torch.full((384, 80, 3), 0.01)),
         lambda x, w: F.conv1d(x, w, None, 1, 1)),
        ("conv1d Mamba causal dw 1536 k4 L1024 b8", 2.0 * 8 * 1536 * 1027 * 4,
         (torch.full((8, 1536, 1024), 0.5), torch.full((1536, 1, 4), 0.25)),
         lambda x, w: F.conv1d(x, w, None, 1, 3, 1, 1536)),
        ("conv_transpose2d U-Net 128>64 k2 s2 32x32 b8", 2.0 * 8 * 128 * 32 * 32 * 64 * 4,
         (torch.full((8, 128, 32, 32), 0.5), torch.full((128, 64, 2, 2), 0.01)),
         lambda x, w: F.conv_transpose2d(x, w, None, 2)),
        ("conv_transpose2d DCGAN 256>128 k4 s2 p1 8x8 b32", 2.0 * 32 * 256 * 8 * 8 * 128 * 16,
         (torch.full((32, 256, 8, 8), 0.5), torch.full((256, 128, 4, 4), 0.01)),
         lambda x, w: F.conv_transpose2d(x, w, None, 2, 1)),
    ]
    for name, flops, (x, w), fn in ops:
        if only and only not in name:
            continue
        print(f"== {name} ==")
        for threads in [1] + counts:
            torch.set_num_threads(threads)
            with torch.no_grad():
                settle()
                row("op", "torch", threads, measure(lambda: fn(x, w)), flops)
        print()

    for name, shape, out in POOLS:
        if only and only not in name:
            continue
        x = torch.full(shape, 0.5)
        y_numel = shape[0] * shape[1] * out[0] * out[1]
        work = 4.0 * (x.numel() + y_numel)
        print(f"== pool {name} ==")
        for threads in counts:
            torch.set_num_threads(threads)
            settle()
            row("adaptive_avg_pool2d", "torch", threads,
                measure(lambda: F.adaptive_avg_pool2d(x, out)), work)
            if out == (1, 1):
                settle()
                row("global_max_pool2d", "torch adaptive_max_pool2d", threads,
                    measure(lambda: F.adaptive_max_pool2d(x, 1, return_indices=True)), work)
        print()

    for name, shape, out in UPS:
        if only and only not in name:
            continue
        x = torch.full(shape, 0.5)
        work = 4.0 * (x.numel() + shape[0] * shape[1] * out[0] * out[1])
        print(f"== upsample {name} ==")
        for threads in counts:
            torch.set_num_threads(threads)
            settle()
            row("nearest", "torch interpolate", threads,
                measure(lambda: F.interpolate(x, size=out, mode="nearest")), work)
            settle()
            row("bilinear", "torch interpolate", threads,
                measure(lambda: F.interpolate(x, size=out, mode="bilinear", align_corners=False)),
                work)
        print()


if __name__ == "__main__":
    main()
