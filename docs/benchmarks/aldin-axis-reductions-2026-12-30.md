# F32 axis reductions on Apple M5, December 30, 2026

[January 9 handoff and RTX 3060 commands](../worklog/aldin-30-12-2026.md) · [Mensurflow samples](raw/aldin-axis-reductions-2026-12-30/cpu.csv) · [PyTorch samples](raw/aldin-axis-reductions-2026-12-30/torch-cpu.csv) · [CPU test log](raw/aldin-axis-reductions-2026-12-30/cpu-tests.log)

All 65 CPU tests passed. CUDA compilation and RTX 3060 validation are pending.
These measurements cover CPU execution only. On the row-major 1024 × 1024 input,
Mensurflow took about 2.5 times as long to sum columns as to sum rows. The transposed
view also incurs a CPU layout copy inside the timed call.

Base revision `31ef172` with local Week 2 changes. macOS arm64, AppleClang 21, Release,
OpenMP off, one CPU thread for both Mensurflow and PyTorch 2.16.0. Both runners checked
every output against a double-precision reference before timing. Timings include public API
overhead and output allocation with resident inputs. Readback is outside timing.
Three warmups and two calibration calls precede nine single-call samples.
The C++ and Python runners have different call overhead and accumulation strategies.

| Input | Axis | Keep dim | Op | Median ms | Min–max ms | Million elements/s | PyTorch median ms |
|---|---:|---|---|---:|---:|---:|---:|
| 1024 × 1024 | 1 | no | sum | 0.84675 | 0.845708–0.886 | 1238.35 | 0.074791 |
| 1024 × 1024 | 1 | no | mean | 0.847542 | 0.847167–0.85375 | 1237.20 | 0.075875 |
| 1024 × 1024 | 0 | no | sum | 2.075917 | 2.071958–2.183542 | 505.11 | 0.123583 |
| 1024 × 1024 | 0 | no | mean | 2.094458 | 2.072375–2.24975 | 500.64 | 0.117542 |
| 4096 × 32 | 1 | no | sum | 0.031291 | 0.031–0.039667 | 4188.81 | 0.026959 |
| 4096 × 32 | 1 | no | mean | 0.032542 | 0.032375–0.04 | 4027.78 | 0.028833 |
| 32 × 32768 | 1 | no | sum | 1.012208 | 1.009375–1.033334 | 1035.93 | 0.072 |
| 32 × 32768 | 1 | no | mean | 1.012167 | 1.009334–1.036125 | 1035.97 | 0.071166 |
| 1024 × 1024 transposed | 0 | yes | sum | 2.490209 | 2.459917–2.623125 | 421.08 | 0.074667 |
| 1024 × 1024 transposed | 0 | yes | mean | 2.482958 | 2.451708–2.612833 | 422.31 | 0.076625 |

## Reproduce on CPU

Run from the repository root with CMake and Ninja on PATH and PyTorch in the observability environment.

```sh
cmake -S . -B build-reductions -G Ninja -DCMAKE_BUILD_TYPE=Release -DMENSURFLOW_OPENMP=OFF -DMENSURFLOW_CUDA=OFF -DMENSURFLOW_METAL=OFF -DMENSURFLOW_VULKAN=OFF
cmake --build build-reductions -j 6
ctest --test-dir build-reductions --output-on-failure --no-tests=error
./build-reductions/gpu_reduction_benchmark --axis > cpu.csv
observability/.venv/bin/python benchmarks/blas/axis_reduction_torch_benchmark.py cpu.csv > torch-cpu.csv
```

Without `--axis`, the C++ runner still produces the eight full-tensor cases from Week 1.
