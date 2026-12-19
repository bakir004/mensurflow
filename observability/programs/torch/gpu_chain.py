"""PyTorch version of programs/gpu_chain.cpp: upload A, B, D; C = A B; E = C D; read E back."""

import torch


def run(device, iterations, begin, end):
    g = torch.Generator().manual_seed(11)
    a_host = torch.rand(512, 300, generator=g) + 0.1
    b_host = torch.rand(300, 384, generator=g) + 0.1
    d_host = torch.rand(384, 200, generator=g) + 0.1
    begin()
    for _ in range(iterations):
        a, b, d = a_host.to(device), b_host.to(device), d_host.to(device)
        c = a @ b
        e = c @ d
        e.cpu()
    end()
