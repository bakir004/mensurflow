"""Writes shape_nd_torch.hpp: PyTorch's answers for the ops of the 2026-12-01 plan (Vedad's row) on
small fixed inputs, so tests/ops/shape_nd_test.cpp and tests/core/autograd_test.cpp check our
conventions against torch's without needing torch itself: gather_nd and scatter_nd (as torch's
advanced indexing and index_put), as_strided and its gradient, bitcast (Tensor.view(dtype)),
pixel shuffle / unshuffle (depth_to_space / space_to_depth in CRD order, and the ONNX DCR order
written with reshape and permute), unique with inverse indices and counts, and the gradients of
leaky_relu, elu and softplus.

    .venv-reference/Scripts/python tests/reference/shape_nd_torch.py

Inputs are generated here from simple formulas (no random numbers), and each answer is written as a
float or int64 array next to the arguments that produced it. space_to_batch / batch_to_space and
reverse_sequence have no torch op; the tests check them against TensorFlow's and ONNX's documented
examples instead.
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


def literal(v):
    if math.isnan(v):
        return "NAN"
    if math.isinf(v):
        return "INFINITY" if v > 0 else "-INFINITY"
    return repr(float(v)) + "f"


def floats(name, t):
    flat = t.detach().reshape(-1).tolist()
    lines.append(f"inline const std::vector<float> {name} = {{{', '.join(literal(v) for v in flat)}}};")


def ints(name, t):
    # A literal past the int32 range gets LL: MSVC reads 2147483648 as unsigned long, so
    # -2147483648 without it is +2147483648 there.
    flat = [int(v) for v in t.reshape(-1).tolist()]
    body = ", ".join(str(v) + ("LL" if abs(v) > 2147483647 else "") for v in flat)
    lines.append(f"inline const std::vector<std::int64_t> {name} = {{{body}}};")


# ---- gather_nd / scatter_nd on x [4, 3, 2] with 2-index tuples (torch: x[i0, i1])
x = values(24).reshape(4, 3, 2)
tuples = torch.tensor([[3, 1], [0, 2], [3, 1], [1, 0], [2, 2]])  # [5, 2], one repeat
floats("nd_x", x)
ints("nd_tuples", tuples)
floats("gather_nd", x[tuples[:, 0], tuples[:, 1]])
updates = values(10, 2.0, 0.5).reshape(5, 2)
floats("nd_updates", updates)
floats("scatter_nd_add", x.index_put((tuples[:, 0], tuples[:, 1]), updates, accumulate=True))
# Without accumulation torch leaves repeated targets undefined; this case has none repeated.
distinct = tuples[[0, 1, 3, 4]]
ints("nd_tuples_distinct", distinct)
floats("scatter_nd_set", x.index_put((distinct[:, 0], distinct[:, 1]), updates[[0, 1, 3, 4]]))
# batch_dims = 1 (tf.gather_nd(batch_dims=1)): x [2, 3, 4], tuples [2, 2, 1] -> x[b, t]
xb = values(24, 0.5).reshape(2, 3, 4)
tb = torch.tensor([[[2], [0]], [[1], [1]]])
floats("nd_batch_x", xb)
ints("nd_batch_tuples", tb)
floats("gather_nd_batch", torch.stack([xb[b][tb[b, :, 0]] for b in range(2)]))

# ---- as_strided: a sliding window of 3 with step 2 over 11 values, and its gradient
base = values(11, 1.0, 0.25).requires_grad_()
window = torch.as_strided(base, (5, 3), (2, 1))
weights = values(15, 0.5, 1.0).reshape(5, 3)
(window * weights).sum().backward()
floats("strided_base", base.detach())
floats("strided_window", window.detach())
floats("strided_weights", weights)
floats("strided_grad", base.grad)

# ---- bitcast: float32 bits as int32, and int32 bits as float32
special = torch.tensor([1.0, -0.0, 0.0, -2.5, float("inf"), 3.4e38, 1e-45, -1.0])
floats("bitcast_floats", special)
ints("bitcast_bits", special.view(torch.int32).to(torch.int64))
bits = torch.tensor([0x3F800000, 0x7F800000, -2147483648, 1, 0x40490FDB], dtype=torch.int32)
ints("bitcast_ints", bits.to(torch.int64))
floats("bitcast_as_floats", bits.view(torch.float32))

# ---- depth_to_space / space_to_depth: x [2, 8, 2, 3], block 2
d = values(96, 0.5).reshape(2, 8, 2, 3)
floats("depth_x", d)
floats("pixel_shuffle", F.pixel_shuffle(d, 2))                      # CRD
n, c, h, w = d.shape
b = 2
dcr = d.reshape(n, b, b, c // (b * b), h, w).permute(0, 3, 4, 1, 5, 2).reshape(n, c // (b * b), h * b, w * b)
floats("depth_to_space_dcr", dcr)                                    # ONNX DepthToSpace, mode DCR
s = values(96, 0.25, 1.0).reshape(2, 2, 4, 6)
floats("space_x", s)
floats("pixel_unshuffle", F.pixel_unshuffle(s, 2))                  # CRD
n, c, h, w = s.shape
std = s.reshape(n, c, h // b, b, w // b, b).permute(0, 3, 5, 1, 2, 4).reshape(n, c * b * b, h // b, w // b)
floats("space_to_depth_dcr", std)                                    # ONNX SpaceToDepth

# ---- unique: duplicates, -0 and +0, and two NaNs
u = torch.tensor([2.0, float("nan"), -0.0, 1.0, 0.0, float("nan"), 2.0, -1.0, 1.0, 7.5])
vals, inverse, counts = torch.unique(u, sorted=True, return_inverse=True, return_counts=True)
floats("unique_x", u)
floats("unique_values", vals)
ints("unique_inverse", inverse)
ints("unique_counts", counts)
u2 = values(24, 1.0).reshape(4, 6).round()
vals, inverse, counts = torch.unique(u2, sorted=True, return_inverse=True, return_counts=True)
floats("unique2_x", u2)
floats("unique2_values", vals)
ints("unique2_inverse", inverse)
ints("unique2_counts", counts)

# ---- activation gradients, including the kinks, NaN and infinities
a = torch.tensor([0.0, -0.0, 0.25, 0.5, 0.6, -1.0, -3.5, 4.0, 12.0, -30.0, float("nan"), float("inf"),
                  float("-inf")])
floats("act_x", a)
grad_out = values(a.numel(), 0.5, 1.0)
floats("act_upstream", grad_out)
for name, fn in (("leaky_relu", lambda z: F.leaky_relu(z, 0.1)),
                 ("elu", lambda z: F.elu(z, 1.5)),
                 ("softplus", lambda z: F.softplus(z, 2.0, 1.0))):
    z = a.clone().requires_grad_()
    (fn(z) * grad_out).sum().backward()
    floats(f"{name}_grad", z.grad)

header = f"""// Generated by tests/reference/shape_nd_torch.py with PyTorch {torch.__version__}; do not edit.
// PyTorch's answers for the shape, indexing and activation-backward ops of the 2026-12-01 plan on
// small fixed inputs (see the script for the calls).
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace torch_nd_reference {{

"""
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shape_nd_torch.hpp")
with open(path, "w", encoding="utf-8", newline="\n") as f:
    f.write(header + "\n".join(lines) + "\n\n} // namespace torch_nd_reference\n")
print("wrote", path)
