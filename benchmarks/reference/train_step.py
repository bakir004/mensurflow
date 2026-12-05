"""PyTorch side of benchmarks/train_step_benchmark.cpp: the same training steps (forward, backward,
SGD update) on the same models and batch sizes, median ms per step.

Models:
  mlp   784 -> 1024 -> 1024 -> 10, relu, cross-entropy
  ffn   768 -> 3072 -> 768, relu, mean squared error

    python train_step.py [--threads 24] [--steps 30] [--rounds 3]
"""

import argparse
import statistics
import time

import torch


def make_model(name, batch):
    torch.manual_seed(1)
    widths = [784, 1024, 1024, 10] if name == "mlp" else [768, 3072, 768]
    layers = []
    for i in range(len(widths) - 1):
        scale = 1.0 / widths[i]
        weight = (torch.rand(widths[i], widths[i + 1]) * 2 - 1) * scale
        layers.append((weight.requires_grad_(), torch.zeros(widths[i + 1], requires_grad=True)))
    x = torch.rand(batch, widths[0]) * 2 - 1
    if name == "mlp":
        target = torch.arange(batch) % 10
    else:
        target = torch.rand(batch, widths[-1]) * 2 - 1
    return layers, x, target


def step(name, layers, x, target, learning_rate=1e-3):
    for weight, bias in layers:
        weight.grad = None
        bias.grad = None
    h = x
    for i, (weight, bias) in enumerate(layers):
        h = h @ weight + bias
        if i + 1 < len(layers):
            h = torch.relu(h)
    if name == "mlp":
        loss = torch.nn.functional.cross_entropy(h, target)
    else:
        loss = torch.nn.functional.mse_loss(h, target)
    loss.backward()
    with torch.no_grad():
        for weight, bias in layers:
            weight -= learning_rate * weight.grad
            bias -= learning_rate * bias.grad


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=torch.get_num_threads())
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    print(f"=== PyTorch {torch.__version__}: a training step (forward, backward, SGD), CPU float32 ===")
    print(f"threads {torch.get_num_threads()}, median ms per step over {args.steps} steps, "
          f"median of {args.rounds} rounds")
    for name, batches in (("mlp", (64, 256)), ("ffn", (512,))):
        for batch in batches:
            layers, x, target = make_model(name, batch)
            medians = []
            for _ in range(args.rounds):
                step(name, layers, x, target)  # warm-up
                times = []
                for _ in range(args.steps):
                    start = time.perf_counter()
                    step(name, layers, x, target)
                    times.append((time.perf_counter() - start) * 1e3)
                medians.append(statistics.median(times))
            print(f"{name:5s} {batch:6d} {args.threads:4d} | {statistics.median(medians):9.3f} ms")


if __name__ == "__main__":
    main()
