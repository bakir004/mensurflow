"""Power iteration: the largest eigenvalue of S = A·Aᵀ and its eigenvector.

Same inputs and outputs as power_iteration.cpp.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "common"))
import client  # noqa: E402
import torch  # noqa: E402

dev = client.device()

n = 256
iterations = 200

rng = client.Rng(1)
a = client.random_tensor(rng, (n, n), dev)
x = client.random_tensor(rng, (n,), dev)

# S is symmetric and positive semi-definite, so its largest eigenvalue is real and positive.
s = a @ a.T

x = x * (1.0 / torch.linalg.vector_norm(x).item())
eigenvalue = 0.0
for _ in range(iterations):
    y = torch.mv(s, x)
    eigenvalue = torch.dot(x, y).item()  # the Rayleigh quotient, since x has length 1
    x = y * (1.0 / torch.linalg.vector_norm(y).item())

client.report(
    "power_iteration",
    dev,
    eigenvalue=eigenvalue,
    vector_head=client.head(x, 8),
    vector_asum=x.abs().sum().item(),
)
