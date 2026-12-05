# A training step through the API vs PyTorch: Asja, Ryzen 9 5900X, 2026-12-05

`train_step_benchmark threads=12,24 steps=30 rounds=3` (main at `f13a858`), then `benchmarks/reference/train_step.py --threads 12|24 --steps 30 --rounds 3` (PyTorch 2.15.0+cpu). One step = forward, autograd backward, SGD update. Avast shields off, PC kept awake. Median ms per step.

| Model | Batch | Threads | Before today (spin 2 ms, no cache) | Now | Now / before | PyTorch | PyTorch / now |
|---|---|---|---|---|---|---|---|
| MLP 784-1024-1024-10 | 64 | 12 | 9.49 | 5.28 | 1.80x | 3.48 | 0.66 (PyTorch 1.52x faster) |
| MLP | 64 | 24 | 10.59 | 5.63 | 1.88x | 3.87 | 0.69 (1.45x) |
| MLP | 256 | 12 | 17.40 | 11.73 | 1.48x | 6.82 | 0.58 (1.72x) |
| MLP | 256 | 24 | 18.02 | 11.77 | 1.53x | 6.03 | 0.51 (1.95x) |
| FFN 768-3072-768, MSE | 512 | 12 | 59.62 | 40.45 | 1.47x | 33.41 | 0.83 (1.21x) |
| FFN | 512 | 24 | 66.01 | 48.19 | 1.37x | 21.37 | 0.44 (2.26x) |

- Today's two fixes make a step 1.37-1.88x faster; nearly all of it is the buffer cache ("cache only" in the raw output). The 50 ms spin alone changes nothing here, because the steps run back to back.
- PyTorch is still 1.2-2.3x faster per step, although our matmul is 1.4-2x faster than MKL (which PyTorch uses) on these shapes. The FFN step needs about 14.5 GFLOP of products, about 13 ms at our matmul speed; we take 40-48 ms, so about 30 ms of the step is outside the products (elementwise, bias gradient, loss, autograd bookkeeping, gradient accumulation, SGD). Next: a per-op breakdown of one step.
- The FFN at 24 threads varies between settings (41-77 ms); the 12-thread FFN cache-only cell (68 ms) is also out of line. Treat the FFN rows as rough.

## Raw output

```text
=== A training step through the API: forward, backward, SGD (CPU, float32) ===
median ms per step over 30 steps, median of 3 alternated rounds; gap between steps 0 ms

model  batch  thr | before (spin 2 ms, no cache) |              spin 50 ms only |                   cache only |     now (spin 50 ms + cache) | now / before
mlp       64   12 |                     9.494 ms |                     9.617 ms |                     5.140 ms |                     5.281 ms | 1.80x faster
mlp       64   24 |                    10.591 ms |                    10.889 ms |                     5.652 ms |                     5.626 ms | 1.88x faster
mlp      256   12 |                    17.403 ms |                    17.551 ms |                    11.821 ms |                    11.728 ms | 1.48x faster
mlp      256   24 |                    18.020 ms |                    18.435 ms |                    11.646 ms |                    11.766 ms | 1.53x faster
ffn      512   12 |                    59.619 ms |                    59.698 ms |                    68.377 ms |                    40.447 ms | 1.47x faster
ffn      512   24 |                    66.005 ms |                    76.771 ms |                    41.369 ms |                    48.187 ms | 1.37x faster

=== PyTorch 2.15.0+cpu: a training step (forward, backward, SGD), CPU float32 ===
threads 12, median ms per step over 30 steps, median of 3 rounds
mlp       64   12 |     3.480 ms
mlp      256   12 |     6.821 ms
ffn      512   12 |    33.413 ms
=== PyTorch 2.15.0+cpu: a training step (forward, backward, SGD), CPU float32 ===
threads 24, median ms per step over 30 steps, median of 3 rounds
mlp       64   24 |     3.868 ms
mlp      256   24 |     6.029 ms
ffn      512   24 |    21.365 ms
```
