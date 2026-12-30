# Full-tensor F32 max and min on Apple M5, December 30, 2026

[January 16 handoff and RTX 3060 commands](../worklog/aldin-30-12-2026.md#january-16-handoff) · [Mensurflow samples](raw/aldin-extrema-2026-12-30/cpu.csv) · [PyTorch samples](raw/aldin-extrema-2026-12-30/torch-cpu.csv) · [CPU test log](raw/aldin-extrema-2026-12-30/cpu-tests.log)

The CPU-only suite passed 65/65 tests. CUDA compilation and runtime verification are pending.
For 1,000,003 elements, increasing the stride from one to two raised median CPU time
from 1.81 to 2.80 ms for max and from 0.90 to 1.91 ms for min. The CPU path packs
the stepped view during each call. The CUDA implementation reads that stride directly.

Base revision `fce79c7` with local Week 3 changes. Apple M5, macOS arm64, AppleClang 21,
Release, OpenMP disabled. Mensurflow and PyTorch 2.16.0 each used one CPU thread.
Inputs match the [January 2 cases](aldin-reductions-2026-12-29.md). The C++ runner checks
each scalar against the extrema of the logical host values. PyTorch replays the same inputs
and checks against a double-precision CPU reduction. Each runner takes three warmups,
two calibration calls and nine single-call wall samples. Inputs are resident and output
allocation is timed. Readback is outside timing. Python and C++ call overhead differ.

| Op | Elements | Stride | Median ms | Min–max ms | Million elements/s | PyTorch median ms |
|---|---:|---:|---:|---:|---:|---:|
| max | 1,024 | 1 | 0.002542 | 0.002458–0.002708 | 402.83 | 0.001083 |
| min | 1,024 | 1 | 0.001666 | 0.0015–0.004416 | 614.65 | 0.001041 |
| max | 1,000,003 | 1 | 1.806 | 1.802583–1.835667 | 553.71 | 0.226208 |
| min | 1,000,003 | 1 | 0.901583 | 0.901458–0.909458 | 1109.16 | 0.226209 |
| max | 10,000,000 | 1 | 18.209167 | 18.006125–18.52475 | 549.17 | 2.261167 |
| min | 10,000,000 | 1 | 9.073292 | 9.03–9.195125 | 1102.14 | 2.281709 |
| max | 1,000,003 | 2 | 2.798166 | 2.788208–3.091458 | 357.38 | 0.513792 |
| min | 1,000,003 | 2 | 1.909625 | 1.887375–2.006084 | 523.66 | 0.51675 |

## CPU reproduction

From the repository root with CMake and Ninja on PATH and PyTorch in the dashboard environment

```sh
cmake -S . -B build-reductions -G Ninja -DCMAKE_BUILD_TYPE=Release -DMENSURFLOW_OPENMP=OFF -DMENSURFLOW_CUDA=OFF -DMENSURFLOW_METAL=OFF -DMENSURFLOW_VULKAN=OFF
cmake --build build-reductions -j 6
ctest --test-dir build-reductions --output-on-failure --no-tests=error
./build-reductions/gpu_reduction_benchmark --extrema > cpu.csv
observability/.venv/bin/python benchmarks/blas/axis_reduction_torch_benchmark.py cpu.csv > torch-cpu.csv
```
