"""Scaled dot-product attention over several heads: softmax(Q·Kᵀ / √d)·V for every head.

Same inputs and outputs as attention.cpp.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "common"))
import client  # noqa: E402
import torch  # noqa: E402

dev = client.device()

heads = 4
sequence = 64
dim = 64  # √64 = 8, so the scale 1/8 is exact in both languages

rng = client.Rng(4)
q = client.random_tensor(rng, (heads, sequence, dim), dev)
k = client.random_tensor(rng, (heads, sequence, dim), dev)
v = client.random_tensor(rng, (heads, sequence, dim), dev)

# One gemm per head: scores[h] = (1/8)·Q[h]·K[h]ᵀ. With beta = 0, baddbmm ignores its input.
unused = torch.empty(heads, sequence, sequence, device=dev)
scores = torch.baddbmm(unused, q, k.transpose(1, 2), beta=0, alpha=1.0 / 8.0)
probs = torch.softmax(scores, dim=2)
output = torch.bmm(probs, v)

client.report(
    "attention",
    dev,
    output_total=client.total(output),
    output_head=client.head(output, 8),
    probs_head=client.head(probs, 8),
)
