"""Training-step benchmark: the PyTorch version of train_bench.cpp (the same models, shapes and timing).

    uv run client/train_bench.py --device metal [--runs 20] [--only mlp]
"""
import argparse
import json
import pathlib
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "common"))
import client  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def param(rng, shape, dev, scale):
    return client.random_tensor(rng, shape, dev, scale).requires_grad_()


def mlp(rng, dev):
    x = client.random_tensor(rng, [256, 784], dev)
    labels = (torch.arange(256) % 10).to(dev)
    w1, b1 = param(rng, [1024, 784], dev, 1 / 32), param(rng, [1024], dev, 1 / 32)
    w2, b2 = param(rng, [1024, 1024], dev, 1 / 32), param(rng, [1024], dev, 1 / 32)
    w3, b3 = param(rng, [10, 1024], dev, 1 / 32), param(rng, [10], dev, 1 / 32)

    def loss():
        h = torch.relu(F.linear(x, w1, b1))
        h = torch.relu(F.linear(h, w2, b2))
        return F.cross_entropy(F.linear(h, w3, b3), labels)

    return "mlp", [w1, b1, w2, b2, w3, b3], loss


def cnn(rng, dev):
    x = client.random_tensor(rng, [64, 3, 32, 32], dev)
    labels = (torch.arange(64) % 10).to(dev)
    c1, d1 = param(rng, [32, 3, 3, 3], dev, 1 / 4), param(rng, [32], dev, 1 / 16)
    c2, d2 = param(rng, [64, 32, 3, 3], dev, 1 / 16), param(rng, [64], dev, 1 / 16)
    w, b = param(rng, [10, 4096], dev, 1 / 64), param(rng, [10], dev, 1 / 64)

    def loss():
        h = F.max_pool2d(torch.relu(F.conv2d(x, c1, d1, padding=1)), 2)
        h = F.max_pool2d(torch.relu(F.conv2d(h, c2, d2, padding=1)), 2)
        return F.cross_entropy(F.linear(h.flatten(1), w, b), labels)

    return "cnn", [c1, d1, c2, d2, w, b], loss


def transformer(rng, dev):
    b, l, d, heads = 16, 128, 256, 4
    x = client.random_tensor(rng, [b, l, d], dev)
    target = client.random_tensor(rng, [b, l, d], dev)
    g1, e1 = torch.ones(d, device=dev, requires_grad=True), torch.zeros(d, device=dev, requires_grad=True)
    g2, e2 = torch.ones(d, device=dev, requires_grad=True), torch.zeros(d, device=dev, requires_grad=True)
    wq, wk, wv = (param(rng, [d, d], dev, 1 / 16) for _ in range(3))
    wo = param(rng, [d, d], dev, 1 / 16)
    w1, c1 = param(rng, [4 * d, d], dev, 1 / 16), param(rng, [4 * d], dev, 1 / 16)
    w2, c2 = param(rng, [d, 4 * d], dev, 1 / 32), param(rng, [d], dev, 1 / 16)

    def split(t):
        return t.reshape(b, l, heads, d // heads).permute(0, 2, 1, 3)

    def loss():
        h = F.layer_norm(x, [d], g1, e1)
        a = F.scaled_dot_product_attention(split(F.linear(h, wq)), split(F.linear(h, wk)), split(F.linear(h, wv)),
                                           is_causal=True)
        y = x + F.linear(a.permute(0, 2, 1, 3).reshape(b, l, d), wo)
        m = F.linear(F.gelu(F.linear(F.layer_norm(y, [d], g2, e2), w1, c1)), w2, c2)
        return F.mse_loss(y + m, target)

    return "transformer", [g1, e1, g2, e2, wq, wk, wv, wo, w1, c1, w2, c2], loss


def median_us(runs, dev, f):
    times = []
    for i in range(runs + 3):  # 3 warm-up runs
        start = time.perf_counter()
        f()
        sync(dev)
        if i >= 3:
            times.append((time.perf_counter() - start) * 1e6)
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--only")
    args = parser.parse_args()
    dev = client.device()
    torch.set_num_threads(torch.get_num_threads())
    rng = client.Rng(9)
    for make in (mlp, cnn, transformer):
        name, params, loss = make(rng, dev)
        if args.only and args.only != name:
            continue
        opt = torch.optim.SGD(params, lr=1e-3)

        def forward():
            with torch.no_grad():
                loss()

        def step():
            opt.zero_grad()
            loss().backward()
            opt.step()

        fwd = median_us(args.runs, dev, forward)
        stp = median_us(args.runs, dev, step)
        with torch.no_grad():
            value = loss().item()
        print(json.dumps({"model": name, "device": f"torch_{dev.type}", "forward_us": round(fwd, 1),
                          "step_us": round(stp, 1), "loss": value}), flush=True)


if __name__ == "__main__":
    main()
