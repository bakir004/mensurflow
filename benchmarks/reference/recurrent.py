"""Matched CPU API reference; optionally verify native forward/backward JSON first.

python benchmarks/reference/recurrent.py --native build-opt/Release/recurrent_benchmark.exe
Both APIs allocate their outputs. Timings exclude autograd and fixture construction.
"""
import argparse
import json
import subprocess

import torch
import torch.nn.functional as F

from common import header, measure, row, settle


def values(shape, seed):
    count = 1
    for n in shape:
        count *= n
    # Same integer sequence and float32 arithmetic as the native harness.
    return (((torch.arange(count, dtype=torch.int64) * 17 + seed * 13) % 101)
            .to(torch.float32) / 100 - 0.5).reshape(shape)


def arguments(gates, batch, inputs, hidden):
    shapes = [(batch, inputs), (batch, hidden), (batch, hidden),
              (gates * hidden, inputs), (gates * hidden, hidden),
              (gates * hidden,), (gates * hidden,)]
    return [values(shape, i + 1) for i, shape in enumerate(shapes)]


def cell(gates, a):
    x, h, c, wi, wh, bi, bh = a
    if gates == 1:
        return torch._VF.rnn_tanh_cell(x, h, wi, wh, bi, bh)
    if gates == 3:
        return torch._VF.gru_cell(x, h, wi, wh, bi, bh)
    return torch._VF.lstm_cell(x, (h, c), wi, wh, bi, bh)


def verify(native):
    records = json.loads(subprocess.check_output([native, "--verify"], text=True))
    for record in records:
        if "conv_groups" in record:
            groups = record["conv_groups"]
            a = [values((2, 4, 5), 1), values((4, 4 // groups, 3), 2), values((4,), 3)]
            for tensor in a:
                tensor.requires_grad_()
            output = F.conv_transpose1d(*a, stride=2, padding=1, output_padding=1,
                                        groups=groups, dilation=2)
            output.sum().backward()
            torch.testing.assert_close(torch.tensor(record["output"], dtype=torch.float32), output.detach().flatten(),
                                       atol=2e-6, rtol=2e-5)
            for tensor, grad in zip(a, record["grads"]):
                torch.testing.assert_close(torch.tensor(grad, dtype=torch.float32), tensor.grad.flatten(),
                                           atol=3e-6, rtol=3e-5)
            continue
        gates = record["gates"]
        a = arguments(gates, 3, 5, 7)
        for i, tensor in enumerate(a):
            tensor.requires_grad_(i != 2 or gates == 4)
        result = cell(gates, a)
        output, state = result if gates == 4 else (result, None)
        loss = output.sum() + (state.sum() if state is not None else 0)
        loss.backward()
        torch.testing.assert_close(torch.tensor(record["output"], dtype=torch.float32), output.detach().flatten(),
                                   atol=2e-6, rtol=2e-5)
        if state is not None:
            torch.testing.assert_close(torch.tensor(record["state"], dtype=torch.float32), state.detach().flatten(),
                                       atol=2e-6, rtol=2e-5)
        for tensor, grad in zip(a, record["grads"]):
            if grad is not None:
                torch.testing.assert_close(torch.tensor(grad, dtype=torch.float32), tensor.grad.flatten(),
                                           atol=3e-6, rtol=3e-5)
    print("Native/PyTorch forward and every parameter gradient: PASS (RNN, GRU, LSTM, conv_transpose1d)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.native:
        verify(args.native)
    if args.verify_only:
        return
    header("Recurrent cells / transposed 1D convolution, allocation included")
    print(torch.__config__.show())
    with torch.no_grad():
        for batch in (1, 4, 32):
            for gates in (1, 3, 4):
                a = arguments(gates, batch, 128, 128)
                for threads in (1, 6, 12, 24):
                    torch.set_num_threads(threads)
                    settle()
                    timing = measure(lambda: cell(gates, a))
                    name = {1: "rnn", 3: "gru", 4: "lstm"}[gates]
                    row(f"{name} b{batch}", "torch", threads, timing,
                        2 * batch * gates * 128 * 256)
        for groups in (1, 4):
            x, w, b = values((4, 16, 128), 1), values((16, 16 // groups, 3), 2), values((16,), 3)
            for threads in (1, 6, 12, 24):
                torch.set_num_threads(threads)
                settle()
                timing = measure(lambda: F.conv_transpose1d(x, w, b, 2, 1, 1, groups))
                row(f"transpose1d g{groups}", "torch", threads, timing,
                    2 * 4 * 16 * 128 * (16 // groups) * 3)
        for batch in (1, 4, 16, 64):
            x, weight = values((batch, 784), 1), values((512, 784), 2)
            for threads in (1, 6, 12, 24):
                torch.set_num_threads(threads)
                settle()
                timing = measure(lambda: F.linear(x, weight))
                row(f"dense b{batch}", "torch", threads, timing, 2 * batch * 784 * 512)


if __name__ == "__main__":
    main()
