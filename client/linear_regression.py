"""Linear regression by gradient descent: find w with y ≈ X·w by minimizing the mean squared error.

Same inputs and outputs as linear_regression.cpp.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "common"))
import client  # noqa: E402
import torch  # noqa: E402

dev = client.device()

n = 1024
d = 16
steps = 200
# The gradient of mean((X·w − y)²) is (2/n)·Xᵀ(X·w − y); a learning rate of 0.5 makes the step
# 0.5 · 2/n = 1/1024, a power of two, so both languages use exactly the same number.
step_size = 1.0 / 1024.0

rng = client.Rng(2)
x = client.random_tensor(rng, (n, d), dev)
w_true = client.random_tensor(rng, (d,), dev)
noise = client.random_tensor(rng, (n,), dev, scale=1.0 / 64.0)

# addmv computes beta·input + alpha·(mat @ vec), the same as our gemv.
y = torch.addmv(noise, x, w_true)

w = torch.zeros(d, device=dev)
for _ in range(steps):
    r = torch.addmv(y, x, w, beta=-1)  # r = X·w − y
    w = torch.addmv(w, x.T, r, alpha=-step_size)  # w −= step·Xᵀr

r = torch.addmv(y, x, w, beta=-1)
loss = torch.dot(r, r).item() / n

client.report(
    "linear_regression",
    dev,
    loss=loss,
    w=client.values(w),
    w_true=client.values(w_true),
)
