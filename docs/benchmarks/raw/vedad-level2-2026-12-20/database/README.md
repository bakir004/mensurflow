# Shared database upload, 2026-12-20 evening

Vedad's level-2 results in the team's Neon database, saved through the dashboard's own job queue
(`observability/serve.py`), so the rows have the same form as everyone else's.

| | |
|---|---|
| Revision | `ead6f89` (`main`, clean tree: `git_dirty = false`); level 2 itself is `c0068d9` |
| Person / machine | Vedad / `DESKTOP-LULEDCM` (machine id 5: Ryzen 5 5500, `cpu:0` + `vulkan:0` = RX 5700) |
| Build | `build-level2` (MSVC Release, `MENSURFLOW_VULKAN=ON`, `MENSURFLOW_ENABLE_TRACING=ON`), rebuilt at `ead6f89` |
| Python | `.venv-reference` (Python 3.15.1, torch 2.15.0+cpu) plus `psycopg[binary]` 3.3.10 |
| Timing | dashboard default: 1 s of calls per cell after one warm-up, median stored; threads = all 12 |
| Validation | off (`MENSURFLOW_VULKAN_VALIDATION=0`), as for any benchmark |

Before the upload, the level-2 test was rerun at `ead6f89` (other people's commits came after
`c0068d9`): `gpu_level2_test --require-vulkan --require-validation`, normal and staging, passed with
0 validation errors and the same 48-op chain with 0 submits, waits and transfers.

Saved:

- **27 `measurements` rows:** `matvec`, `gemv`, `ger` x {`cpu_simd`, `cpu_threaded`, `vulkan`} x
  {small 64, medium 256, large 1024}. Every Vulkan row has `check_ok = true` against the CPU
  (largest error 1.2e-4, `gemv` at 1024). `cpu_seq` is "no device": `observe_scalar` is only built
  with Clang/GCC (`observability/CMakeLists.txt`), not MSVC.
- **9 `benchmarks` rows:** the same ops at the same sizes, `cpu:0` against PyTorch `cpu`.
  PyTorch has no AMD GPU device on Windows, so there is no Vulkan-against-PyTorch pair here.

The connection strings are in the repository's git-ignored `.env`. Neither file here contains them.

| File | What |
|---|---|
| `dashboard-jobs-events.jsonl` | every Server-Sent Event of the six jobs (3 kernel jobs, 3 bench jobs), including the stored rows and their ids |
| `readback.txt` | the rows read back from Neon afterwards with a separate connection: 27 + 9 rows, 27 in `latest_measurements` |

Reproduce (Git Bash, repository root, `.env` present):

```
.venv-reference/Scripts/python -m pip install "psycopg[binary]>=3.2"
cmake --build build-level2 --config Release --target observe gpu_level2_test
MENSURFLOW_USER=Vedad MENSURFLOW_VULKAN_VALIDATION=0 .venv-reference/Scripts/python observability/serve.py \
  --bin build-level2/observability/Release/observe.exe
# then on http://localhost:8765 as Vedad: Kernels, size small/medium/large, run matvec, gemv, ger
# (SIMD, threaded, Vulkan); Benchmarks, cpu:0 against torch cpu, the same three ops.
# The same jobs were submitted here as POST /api/jobs with these cells and items.
```
