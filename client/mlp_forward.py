"""A two-layer MLP forward pass: softmax(relu(X·W1 + b1)·W2 + b2).

Same inputs and outputs as mlp_forward.cpp.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "common"))
import client  # noqa: E402
import torch  # noqa: E402

dev = client.device()

batch = 64
inputs = 128
hidden = 256
classes = 10

rng = client.Rng(3)
x = client.random_tensor(rng, (batch, inputs), dev)
w1 = client.random_tensor(rng, (inputs, hidden), dev, scale=1.0 / 16.0)
b1 = client.random_tensor(rng, (hidden,), dev, scale=1.0 / 16.0)
w2 = client.random_tensor(rng, (hidden, classes), dev, scale=1.0 / 16.0)
b2 = client.random_tensor(rng, (classes,), dev, scale=1.0 / 16.0)

# addmm computes beta·input + alpha·(A @ B), with the [n] bias broadcast to every row.
h = torch.relu(torch.addmm(b1, x, w1))
logits = torch.addmm(b2, h, w2)
probs = torch.softmax(logits, dim=1)

client.report(
    "mlp_forward",
    dev,
    logits_total=client.total(logits),
    logits_row0=client.head(logits, classes),
    probs_row0=client.head(probs, classes),
    hidden_total=client.total(h),
)
