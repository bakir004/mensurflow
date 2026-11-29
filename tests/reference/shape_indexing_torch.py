"""Writes shape_indexing_torch.hpp: PyTorch's answers for the ops of the 2026-11-20 plan on small
fixed inputs, so tests/ops/scatter_masked_test.cpp checks our conventions against torch's without
needing torch itself (reflect padding, roll direction, repeat order, diagonal offsets, scatter_reduce
with and without include_self, index_put accumulation, masked ops, nonzero, group_norm forward and
backward, the Xavier / He scales and clip_grad_norm's total).

    .venv-reference/Scripts/python tests/reference/shape_indexing_torch.py

Inputs are generated here from simple formulas (no random numbers), and each answer is written as a
float or int64 array next to the arguments that produced it.
"""

import math
import os

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)
lines = []


def values(n, scale=1.0, shift=0.0):
    """Distinct values: ((i * 37) % 23 - 11) / 4 * scale + shift."""
    return torch.tensor([((i * 37) % 23 - 11) / 4.0 * scale + shift for i in range(n)], dtype=torch.float32)


def floats(name, t):
    flat = t.detach().reshape(-1).tolist()
    body = ", ".join(repr(float(v)) + "f" if math.isfinite(v) else ("NAN" if math.isnan(v) else
                                                                     ("INFINITY" if v > 0 else "-INFINITY"))
                     for v in flat)
    lines.append(f"inline const std::vector<float> {name} = {{{body}}};")


def ints(name, t):
    flat = t.reshape(-1).tolist()
    lines.append(f"inline const std::vector<std::int64_t> {name} = {{{', '.join(str(int(v)) for v in flat)}}};")


def scalar(name, v):
    lines.append(f"inline constexpr double {name} = {float(v)!r};")


# ---- copies: x is values(24) as [2, 3, 4]
x = values(24).reshape(2, 3, 4)
floats("x234", x)
floats("pad_reflect", F.pad(x, (2, 3, 1, 2), mode="reflect"))      # last two dims
floats("pad_replicate", F.pad(x, (3, 1, 0, 2), mode="replicate"))
floats("roll_1_m2", torch.roll(x, shifts=(1, -2), dims=(0, 2)))
floats("roll_flat_5", torch.roll(x, shifts=5))
floats("repeat_2_1_1_2", x.repeat(2, 1, 1, 2))
floats("flip_0_2", torch.flip(x, dims=(0, 2)))
floats("tril_m1", torch.tril(x, -1))
floats("triu_1", torch.triu(x, 1))
floats("diagonal_1_0_2", torch.diagonal(x, offset=1, dim1=0, dim2=2))
floats("diagonal_m1_1_2", torch.diagonal(x, offset=-1, dim1=1, dim2=2))

# ---- scatter family on a [3, 5] input along axis 1 with duplicate targets
base = values(15, 0.5, 1.0).reshape(3, 5)
src = values(12, 2.0).reshape(3, 4)
index = torch.tensor([[0, 4, 0, 2], [1, 1, 1, 3], [4, 3, 2, 4]])
floats("scatter_x", base)
floats("scatter_src", src)
ints("scatter_index", index)
for reduce in ("sum", "prod", "mean", "amax", "amin"):
    for include_self in (True, False):
        out = base.scatter_reduce(1, index, src, reduce=reduce, include_self=include_self)
        floats(f"scatter_reduce_{reduce}_{'self' if include_self else 'noself'}", out)
# Gradients of scatter_reduce amax with a tie: x[0, 0] = src[0, 0] = 5 is the result.
tx = base.clone()
tsrc = src.clone()
tx[0, 0] = 5.0
tsrc[0, 0] = 5.0
tx.requires_grad_()
tsrc.requires_grad_()
weights = values(15, 1.0, 0.25).reshape(3, 5)
(tx.scatter_reduce(1, index, tsrc, reduce="amax", include_self=True) * weights).sum().backward()
floats("amax_tie_x", tx.detach())
floats("amax_tie_src", tsrc.detach())
floats("amax_tie_weights", weights)
floats("amax_tie_grad_x", tx.grad)
floats("amax_tie_grad_src", tsrc.grad)
tx.grad = None
tsrc.grad = None
(tx.scatter_reduce(1, index, tsrc, reduce="mean", include_self=False) * weights).sum().backward()
floats("mean_noself_grad_x", tx.grad)
floats("mean_noself_grad_src", tsrc.grad)

# ---- index_put on [4, 3, 2] with two broadcast index tensors and duplicates
ip = values(24, 0.5).reshape(4, 3, 2)
i0 = torch.tensor([[0], [3], [0]])      # [3, 1]
i1 = torch.tensor([2, 2])               # [2]   -> broadcast [3, 2]
vals = values(12, 1.5, 0.5).reshape(3, 2, 2)
floats("index_put_x", ip)
ints("index_put_i0", i0)
ints("index_put_i1", i1)
floats("index_put_values", vals)
floats("index_put_accumulate", ip.index_put((i0, i1), vals, accumulate=True))

# ---- masks
mx = values(12).reshape(3, 4)
mask = torch.tensor([[True, False, True, True], [False, False, True, False], [True, True, False, True]])
floats("mask_x", mx)
ints("mask_bits", mask.to(torch.int64))
floats("masked_select", torch.masked_select(mx, mask))
source = values(10, 3.0, 7.0)
floats("masked_source", source)
floats("masked_scatter", mx.masked_scatter(mask, source))
nz = torch.tensor([[0.0, 1.0, float("nan")], [-0.0, 0.0, -2.0]])
floats("nonzero_x", nz)
ints("nonzero", torch.nonzero(nz))

# ---- group_norm on [2, 6, 5] with 3 groups, weight and bias, and its gradients
gx = values(60, 1.0, 0.5).reshape(2, 6, 5).requires_grad_()
gw = values(6, 0.25, 1.0).requires_grad_()
gb = values(6, 0.1).requires_grad_()
gdy = values(60, 0.7, -0.2).reshape(2, 6, 5)
gy = F.group_norm(gx, 3, gw, gb, 1e-5)
(gy * gdy).sum().backward()
floats("gn_x", gx.detach())
floats("gn_w", gw.detach())
floats("gn_b", gb.detach())
floats("gn_dy", gdy)
floats("gn_y", gy.detach())
floats("gn_dx", gx.grad)
floats("gn_dw", gw.grad)
floats("gn_db", gb.grad)
ix = gx.detach().clone().requires_grad_()
iy = F.instance_norm(ix, weight=gw.detach(), bias=gb.detach(), eps=1e-5)
(iy * gdy).sum().backward()
floats("in_y", iy.detach())
floats("in_dx", ix.grad)

# ---- initialization scales (torch's formulas on a conv weight [8, 3, 5, 5])
fan_in, fan_out = torch.nn.init._calculate_fan_in_and_fan_out(torch.empty(8, 3, 5, 5))
scalar("conv_fan_in", fan_in)
scalar("conv_fan_out", fan_out)
scalar("xavier_uniform_bound", 1.5 * math.sqrt(6.0 / (fan_in + fan_out)))   # gain 1.5
scalar("kaiming_uniform_bound", torch.nn.init.calculate_gain("leaky_relu", 0.2) * math.sqrt(3.0 / fan_out))
scalar("kaiming_normal_std", torch.nn.init.calculate_gain("relu") / math.sqrt(fan_in))
scalar("gain_tanh", torch.nn.init.calculate_gain("tanh"))
scalar("gain_selu", torch.nn.init.calculate_gain("selu"))

# ---- clip_grad_norm total and scaled gradients
p1 = torch.nn.Parameter(torch.zeros(3, 4))
p2 = torch.nn.Parameter(torch.zeros(5))
g1 = values(12, 2.0)
g2 = values(5, -3.0, 1.0)
for name, norm_type in (("l2", 2.0), ("l1", 1.0), ("l3", 3.0), ("inf", math.inf)):
    p1.grad = g1.clone().reshape(3, 4)
    p2.grad = g2.clone()
    total = torch.nn.utils.clip_grad_norm_([p1, p2], max_norm=1.25, norm_type=norm_type)
    scalar(f"clip_total_{name}", total.item())
    floats(f"clip_g1_{name}", p1.grad)
    floats(f"clip_g2_{name}", p2.grad)
floats("clip_g1", g1)
floats("clip_g2", g2)

header = f"""// Generated by tests/reference/shape_indexing_torch.py with PyTorch {torch.__version__}; do not edit.
// PyTorch's answers for the shape, indexing, scatter, normalization, initialization and clipping
// ops of the 2026-11-20 plan on small fixed inputs (see the script for the calls).
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace torch_reference {{

"""
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shape_indexing_torch.hpp")
with open(path, "w", encoding="utf-8", newline="\n") as f:
    f.write(header + "\n".join(lines) + "\n\n} // namespace torch_reference\n")
print("wrote", path)
