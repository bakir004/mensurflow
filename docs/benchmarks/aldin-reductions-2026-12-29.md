# Full-tensor F32 sum and mean, December 29

[January 2 assignment](../weekly/2026-12-26-plan.md) · [Raw CPU samples](raw/aldin-reductions-2026-12-29/cpu.csv)

Apple M5, macOS arm64, AppleClang 21, Release, one CPU thread, OpenMP unavailable.
Base revision `0b89ea7` plus the local reduction changes. CUDA compilation, RTX 3060 execution
and GPU timings are pending. The local strict test exited 1 because no CUDA device was present.

Each case checks the public API against a double-precision host reference. The wall time includes
output allocation, any layout handling and synchronization. Input creation and scalar readback
are outside the timer. The harness runs three warm-ups, two calibration calls and nine samples.
The stride-two CPU path includes making the input contiguous.

| Operation | Elements | Stride | Median ms | Min–max ms | Million elements/s |
|---|---:|---:|---:|---:|---:|
| sum | 1,024 | 1 | 0.001709 | 0.001708–0.001959 | 599.18 |
| mean | 1,024 | 1 | 0.001833 | 0.001709–0.004709 | 558.65 |
| sum | 1,000,003 | 1 | 0.969917 | 0.967625–0.978625 | 1031.02 |
| mean | 1,000,003 | 1 | 0.967625 | 0.96725–0.978 | 1033.46 |
| sum | 10,000,000 | 1 | 11.13875 | 9.691875–16.226958 | 897.77 |
| mean | 10,000,000 | 1 | 12.217125 | 11.372167–13.33525 | 818.52 |
| sum | 1,000,003 | 2 | 2.252916 | 2.244459–2.267167 | 443.87 |
| mean | 1,000,003 | 2 | 1.965375 | 1.955125–1.98125 | 508.81 |

## Local reproduction

```sh
cmake -S . -B build-reductions -G Ninja -DCMAKE_BUILD_TYPE=Release -DMENSURFLOW_CUDA=OFF -DMENSURFLOW_METAL=OFF -DMENSURFLOW_VULKAN=OFF -DMENSURFLOW_OPENMP=OFF
cmake --build build-reductions --target gpu_reduction_test gpu_reduction_benchmark cuda_kernel_source_test reduction_test axis_reductions_test autograd_test
ctest --test-dir build-reductions -R '^(gpu_reduction_test|reduction_test|cuda_kernel_source_test|axis_reductions_test|autograd_test)$' --output-on-failure
./build-reductions/gpu_reduction_benchmark > cpu.csv
```

All five targeted tests passed. The [full CPU-only suite](raw/aldin-reductions-2026-12-29/cpu-tests.log)
also passed all 65 tests in 94.74 seconds with OpenMP and GPU backends disabled. The source simulation checks indexing and reduction arithmetic.
CUDA compilation, warp synchronization, stream residency and workspace lifetime need the hardware run.

## RTX 3060 handoff

Run in a Visual Studio x64 Developer PowerShell with CUDA Toolkit 12.9 or newer.
Use the same build for CPU and CUDA rows. Record the revision, local changes and driver
with the results. Stop on any failed command.

```powershell
git rev-parse HEAD
git status --short
nvidia-smi --query-gpu=name,driver_version --format=csv
cmake -S . -B build-cuda-red -G Ninja -DCMAKE_BUILD_TYPE=Release -DMENSURFLOW_CUDA=ON -DMENSURFLOW_VULKAN=OFF
cmake --build build-cuda-red --target cuda_jit_test gpu_reduction_test gpu_reduction_benchmark gpu_relu_test
.\build-cuda-red\cuda_jit_test.exe
.\build-cuda-red\gpu_reduction_test.exe --require-cuda
.\build-cuda-red\gpu_relu_test.exe --require-cuda
.\build-cuda-red\gpu_reduction_benchmark.exe | Out-File -Encoding ascii reductions.csv
```

Expect eight CPU rows and eight per CUDA device. The runner measures synchronized wall time.
GPU events, matched PyTorch CUDA results and shared dashboard rows are still outstanding.
