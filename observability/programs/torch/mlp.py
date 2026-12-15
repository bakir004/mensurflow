"""PyTorch version of programs/mlp.cpp, for the Benchmarks page: the same shapes and the same steps.
begin() and end() bracket the timed part (torch_bench.py synchronizes the device at both)."""

import torch
import torch.nn.functional as F


def run(device, iterations, begin, end):
    g = torch.Generator().manual_seed(1)
    x = (torch.rand(256, 512, generator=g) + 0.1).to(device)
    w1 = (torch.rand(512, 1024, generator=g) + 0.1).to(device).requires_grad_()
    b1 = (torch.rand(1024, generator=g) + 0.1).to(device)
    w2 = (torch.rand(1024, 64, generator=g) + 0.1).to(device).requires_grad_()
    begin()
    for _ in range(iterations):
        h = torch.relu(x @ w1 + b1)
        logits = h @ w2
        p = torch.exp(logits)
        z = p.sum(1, keepdim=True)
        loss = (p / z).mean()
        loss.backward()
        joined = torch.cat([h, h], 1)
        F.pad(joined, (1, 1))
        F.dropout(h, 0.1, training=True)
        w1.grad = None
        w2.grad = None
    end()
