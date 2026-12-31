"""data_movement.cpp in PyTorch: the same inputs, the same printed values.

PyTorch has the same rule: an op never moves its inputs. Mixing devices is an error ("Expected all tensors
to be on the same device"), .to() is the move, and reading values on the host (.tolist(), .item(), print)
copies them back. The one difference: PyTorch counts no transfers, so there is no "+1 up, +0 down" column.

    uv run client/data_movement.py            (or --device metal / cuda / cpu)
"""
import functools
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "common"))
import client  # noqa: E402
import torch  # noqa: E402

gpu = client.device()
cpu = torch.device("cpu")
say = functools.partial(print, file=sys.stderr)  # the steps; stdout gets the JSON line for compare.py
say(f"device: {gpu}\n")

# 1. On the host.
n = 64
rng = client.Rng(7)
a = client.random_tensor(rng, (n, n), cpu, 1.0)
w = client.random_tensor(rng, (n, n), cpu, 1.0 / 64)  # small, so a + a·w stays near a
say(f"1. a, w made on the host: a on {a.device}, w on {w.device}")

# 2. An op does not move its inputs.
if gpu.type != "cpu":
    try:
        torch.matmul(a, w.to(gpu))
    except RuntimeError as e:
        say(f"2. matmul(a, w) with a on the host and w on {gpu}: rejected\n   {str(e).splitlines()[0]}")

# 3. The move, on purpose.
a = a.to(gpu)
w = w.to(gpu)
say(f"3. a = a.to({gpu}), w = w.to({gpu})")

# 4. The loop: each result stays on the GPU; printing copies it to the host, nothing goes back up.
say("4. a = a + a·w, printing a each step:")
heads = []
for step in range(1, 5):
    a = torch.addmm(a, a, w)  # beta·a + alpha·(a·w), with alpha = beta = 1: the same gemm
    values = a.reshape(-1).tolist()  # say(a)
    heads += values[:4]
    say(f"  step {step:<3}" + "".join(f" {v:10.6f}" for v in values[:4]) + f"   on {a.device}")

# 5. Home again, explicitly; then a CPU op on it.
home = a.to(cpu)
say(f"5. home = a.to(cpu): on {home.device}")
row = home[0]
row_norm2 = torch.dot(row, row).item()
say(f"   dot(row 0, row 0) on the CPU: {row_norm2:.6f}\n")

client.report("data_movement", gpu, heads=heads, row_norm2=row_norm2)
