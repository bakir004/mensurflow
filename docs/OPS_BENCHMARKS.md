# Benchmarks: mensurflow against PyTorch

Measured 2027-01-02 on Apple M3 Pro, Darwin 27.2.1; PyTorch 2.16.0 (CPU threads: 5); mensurflow at 8ae98a3 + uncommitted changes.

Regenerate with `make && uv run client/bench_report.py` (the tables are rewritten; the findings are written by hand).

## How it was measured

- **The same work on both sides.** `client/bench.cpp` and `client/bench.py` list the same cases with the same
  inputs: a hash of the element index, exact in float32, so both sides get identical values. Each of our calls
  has a one-call PyTorch counterpart (`dot`, `mm`, `addmm` with alpha, beta or a bias row), so neither side
  launches extra kernels. The *same result* column compares the sum of |values| of every output (1e-3 relative).
- **The same hardware.** Our `cpu` against torch `cpu`, `metal` against `mps`, `cuda` against `cuda`. Vulkan has
  no PyTorch backend: it is compared against `mps`, which runs on the same GPU through Metal.
- **Timing.** Inputs are made and moved to the device first. One call = run the case, then wait for the device
  (`synchronize`), so GPU work is counted to its end. Warm-up calls for at least 0.25 s (so the GPU has
  raised its clock), then 20 timed calls; the table shows the median wall time per call.
  *Streamed* is the other way a program runs: 20 calls queued back to back with one wait at the end,
  divided by 20 (median of 5 batches), so the GPU never waits for the host between calls.
- **Memory.** One run on its own, after emptying the allocator's cache: the most device memory the run held
  above its inputs. Ours: `DeviceStats::peak_bytes` (every buffer held, including ones freed into the reuse
  pool). PyTorch: live tensor bytes (`current_allocated_memory` after every op on MPS, `max_memory_allocated`
  on CUDA). Our CPU has no allocation counter, so CPU memory is not compared per case.
- **Auto-tuning first.** Before measuring, every size of every op was tuned on every device of ours with
  `--autotune --tune-method systematic --tune-seconds 10` (3 timed runs per point
  after a warm-up), and the winner stored in the tuning file, which the measured runs then read. One search
  stops after 10 s or 200 measured points, whichever comes first: small spaces (the CPU's 22 points)
  are searched completely, Vulkan gemm's 11,440 valid points are not, so its tiles are the best the search found, and the
  final check keeps the defaults if they are faster. PyTorch runs as it ships: its libraries (Accelerate/MKL,
  MPS, cuBLAS) choose their own kernels.

Tuning took 9 minutes in all. The cases call the ops with the device on auto (each runs
where its inputs are), and tuning an auto call searches every device, so the first pass searched all of
them and recorded the fastest device too; the passes for the other devices found every size done.

## Summary

Speed is PyTorch's time divided by ours (above 1: we are faster); the mean is geometric, so a case 2×
faster and one 2× slower cancel. Cases with an error or a different result are left out of the means.

| Ours | PyTorch | Cases | We are faster | Mean speed | Mean speed, streamed | Same result |
|---|---|---|---|---|---|---|
| `metal:0` | `mps` | 202 | 103 of 201 | 0.94× | 0.89× | 201 of 202 |
| `vulkan:0` | `mps` | 202 | 18 of 202 | 0.78× | 0.85× | 202 of 202 |
| `cpu` | `cpu` | 202 | 36 of 202 | 0.53× | 0.52× | 202 of 202 |

## Every op

### Ours on `metal:0` against torch `mps`

| Case | Shape | Ours | PyTorch | Speed (torch time / ours) | Streamed: ours | Streamed: PyTorch | Streamed: speed | Ours: memory | PyTorch: memory | Same result |
|---|---|---|---|---|---|---|---|---|---|---|
| `abs` | 2048x2048 | 422 µs | 473 µs | **1.12×** | 280 µs | 288 µs | **1.03×** | 16.0 MB | 16.0 MB | yes |
| `neg` | 2048x2048 | 408 µs | 419 µs | **1.03×** | 262 µs | 266 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `square` | 2048x2048 | 407 µs | 433 µs | **1.07×** | 300 µs | 263 µs | 0.88× | 16.0 MB | 16.0 MB | yes |
| `sign` | 2048x2048 | 407 µs | 441 µs | **1.08×** | 308 µs | 265 µs | 0.86× | 16.0 MB | 16.0 MB | yes |
| `ceil` | 2048x2048 | 666 µs | 697 µs | **1.05×** | 538 µs | 578 µs | **1.07×** | 32.0 MB | 16.0 MB | yes |
| `floor` | 2048x2048 | 428 µs | 417 µs | 0.98× | 268 µs | 272 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `round` | 2048x2048 | 413 µs | 411 µs | 0.99× | 271 µs | 267 µs | 0.98× | 16.0 MB | 16.0 MB | yes |
| `trunc` | 2048x2048 | 432 µs | 434 µs | **1.01×** | 266 µs | 271 µs | **1.02×** | 16.0 MB | 16.0 MB | yes |
| `exp` | 2048x2048 | 404 µs | 419 µs | **1.04×** | 287 µs | 303 µs | **1.06×** | 16.0 MB | 16.0 MB | yes |
| `expm1` | 2048x2048 | 438 µs | 436 µs | 0.99× | 281 µs | 274 µs | 0.98× | 16.0 MB | 16.0 MB | yes |
| `sin` | 2048x2048 | 407 µs | 432 µs | **1.06×** | 261 µs | 271 µs | **1.04×** | 16.0 MB | 16.0 MB | yes |
| `cos` | 2048x2048 | 424 µs | 434 µs | **1.02×** | 270 µs | 274 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `tan` | 2048x2048 | 435 µs | 434 µs | 1.00× | 270 µs | 299 µs | **1.11×** | 16.0 MB | 16.0 MB | yes |
| `tanh` | 2048x2048 | 406 µs | 427 µs | **1.05×** | 326 µs | 269 µs | 0.83× | 16.0 MB | 16.0 MB | yes |
| `sinh` | 2048x2048 | 426 µs | 445 µs | **1.04×** | 265 µs | 271 µs | **1.02×** | 16.0 MB | 16.0 MB | yes |
| `cosh` | 2048x2048 | 418 µs | 807 µs | **1.93×** | 265 µs | 362 µs | **1.37×** | 16.0 MB | 16.0 MB | yes |
| `asin` | 2048x2048 | 429 µs | 421 µs | 0.98× | 295 µs | 276 µs | 0.94× | 16.0 MB | 16.0 MB | yes |
| `acos` | 2048x2048 | 407 µs | 414 µs | **1.02×** | 272 µs | 273 µs | **1.00×** | 16.0 MB | 16.0 MB | yes |
| `atan` | 2048x2048 | 410 µs | 422 µs | **1.03×** | 268 µs | 263 µs | 0.98× | 16.0 MB | 16.0 MB | yes |
| `asinh` | 2048x2048 | 433 µs | 425 µs | 0.98× | 276 µs | 284 µs | **1.03×** | 16.0 MB | 16.0 MB | yes |
| `atanh` | 2048x2048 | 405 µs | 441 µs | **1.09×** | 281 µs | 268 µs | 0.96× | 16.0 MB | 16.0 MB | yes |
| `erf` | 2048x2048 | 405 µs | 406 µs | **1.00×** | 265 µs | 273 µs | **1.03×** | 16.0 MB | 16.0 MB | yes |
| `sigmoid` | 2048x2048 | 437 µs | 429 µs | 0.98× | 285 µs | 265 µs | 0.93× | 16.0 MB | 16.0 MB | yes |
| `relu` | 2048x2048 | 421 µs | 417 µs | 0.99× | 267 µs | 265 µs | 0.99× | 16.0 MB | 16.0 MB | yes |
| `relu6` | 2048x2048 | 423 µs | 403 µs | 0.95× | 269 µs | 271 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `leaky_relu` | 2048x2048 | 424 µs | 449 µs | **1.06×** | 267 µs | 355 µs | **1.33×** | 16.0 MB | 16.0 MB | yes |
| `elu` | 2048x2048 | 427 µs | 425 µs | 1.00× | 292 µs | 278 µs | 0.95× | 16.0 MB | 16.0 MB | yes |
| `selu` | 2048x2048 | 412 µs | 441 µs | **1.07×** | 318 µs | 292 µs | 0.92× | 16.0 MB | 16.0 MB | yes |
| `celu` | 2048x2048 | 426 µs | 424 µs | 1.00× | 312 µs | 293 µs | 0.94× | 16.0 MB | 16.0 MB | yes |
| `gelu` | 2048x2048 | 412 µs | 410 µs | 0.99× | 260 µs | 307 µs | **1.18×** | 16.0 MB | 16.0 MB | yes |
| `gelu_tanh` | 2048x2048 | 430 µs | 424 µs | 0.99× | 325 µs | 281 µs | 0.87× | 16.0 MB | 16.0 MB | yes |
| `silu` | 2048x2048 | 420 µs | 424 µs | **1.01×** | 276 µs | 266 µs | 0.96× | 16.0 MB | 16.0 MB | yes |
| `mish` | 2048x2048 | 404 µs | 406 µs | **1.00×** | 315 µs | 273 µs | 0.87× | 16.0 MB | 16.0 MB | yes |
| `softplus` | 2048x2048 | 428 µs | 434 µs | **1.01×** | 283 µs | 267 µs | 0.95× | 16.0 MB | 16.0 MB | yes |
| `softsign` | 2048x2048 | 402 µs | 1.09 ms | **2.72×** | 306 µs | 1.00 ms | **3.27×** | 16.0 MB | 16.0 MB | yes |
| `hardsigmoid` | 2048x2048 | 415 µs | 438 µs | **1.05×** | 295 µs | 280 µs | 0.95× | 16.0 MB | 16.0 MB | yes |
| `hardswish` | 2048x2048 | 408 µs | 408 µs | 1.00× | 312 µs | 290 µs | 0.93× | 16.0 MB | 16.0 MB | yes |
| `hardtanh` | 2048x2048 | 408 µs | 436 µs | **1.07×** | 302 µs | 295 µs | 0.98× | 16.0 MB | 16.0 MB | yes |
| `hardshrink` | 2048x2048 | 399 µs | 410 µs | **1.03×** | 274 µs | 274 µs | **1.00×** | 16.0 MB | 16.0 MB | yes |
| `softshrink` | 2048x2048 | 482 µs | 438 µs | 0.91× | 275 µs | 273 µs | 0.99× | 16.0 MB | 16.0 MB | yes |
| `thresholded_relu` | 2048x2048 | 401 µs | 414 µs | **1.03×** | 269 µs | 272 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `squared_relu` | 2048x2048 | 409 µs | 728 µs | **1.78×** | 302 µs | 528 µs | **1.75×** | 16.0 MB | 16.0 MB | yes |
| `isnan` | 2048x2048 | 337 µs | 337 µs | 1.00× | 169 µs | 173 µs | **1.02×** | 4.0 MB | 4.0 MB | yes |
| `isinf` | 2048x2048 | 317 µs | 584 µs | **1.84×** | 178 µs | 463 µs | **2.60×** | 4.0 MB | 4.0 MB | yes |
| `copy` | 2048x2048 | 399 µs | 428 µs | **1.07×** | 290 µs | 275 µs | 0.95× | 16.0 MB | 16.0 MB | yes |
| `cast_i32` | 2048x2048 | 709 µs | 714 µs | **1.01×** | 573 µs | 532 µs | 0.93× | 32.0 MB | 16.0 MB | yes |
| `clamp` | 2048x2048 | 411 µs | 442 µs | **1.08×** | 268 µs | 264 µs | 0.99× | 16.0 MB | 16.0 MB | yes |
| `log` | 2048x2048 | 418 µs | 442 µs | **1.06×** | 278 µs | 265 µs | 0.95× | 16.0 MB | 16.0 MB | yes |
| `log2` | 2048x2048 | 403 µs | 434 µs | **1.08×** | 266 µs | 269 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `log10` | 2048x2048 | 429 µs | 430 µs | **1.00×** | 263 µs | 272 µs | **1.04×** | 16.0 MB | 16.0 MB | yes |
| `log1p` | 2048x2048 | 422 µs | 426 µs | **1.01×** | 268 µs | 312 µs | **1.17×** | 16.0 MB | 16.0 MB | yes |
| `sqrt` | 2048x2048 | 418 µs | 419 µs | **1.00×** | 271 µs | 281 µs | **1.04×** | 16.0 MB | 16.0 MB | yes |
| `rsqrt` | 2048x2048 | 422 µs | 434 µs | **1.03×** | 272 µs | 279 µs | **1.03×** | 16.0 MB | 16.0 MB | yes |
| `reciprocal` | 2048x2048 | 419 µs | 422 µs | **1.01×** | 277 µs | 279 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `acosh` | 2048x2048 | 430 µs | 413 µs | 0.96× | 271 µs | 297 µs | **1.10×** | 16.0 MB | 16.0 MB | yes |
| `add` | 2048x2048 | 569 µs | 582 µs | **1.02×** | 431 µs | 401 µs | 0.93× | 16.0 MB | 16.0 MB | yes |
| `sub` | 2048x2048 | 572 µs | 585 µs | **1.02×** | 395 µs | 452 µs | **1.15×** | 16.0 MB | 16.0 MB | yes |
| `mul` | 2048x2048 | 542 µs | 570 µs | **1.05×** | 422 µs | 419 µs | 0.99× | 16.0 MB | 16.0 MB | yes |
| `div` | 2048x2048 | 543 µs | 565 µs | **1.04×** | 441 µs | 408 µs | 0.92× | 16.0 MB | 16.0 MB | yes |
| `maximum` | 2048x2048 | 544 µs | 561 µs | **1.03×** | 444 µs | 455 µs | **1.02×** | 16.0 MB | 16.0 MB | yes |
| `minimum` | 2048x2048 | 553 µs | 553 µs | 1.00× | 437 µs | 402 µs | 0.92× | 16.0 MB | 16.0 MB | yes |
| `pow` | 2048x2048 | 547 µs | 584 µs | **1.07×** | 411 µs | 461 µs | **1.12×** | 16.0 MB | 16.0 MB | yes |
| `atan2` | 2048x2048 | 543 µs | 547 µs | **1.01×** | 397 µs | 451 µs | **1.13×** | 16.0 MB | 16.0 MB | yes |
| `fmod` | 2048x2048 | 889 µs | 814 µs | 0.92× | 749 µs | 712 µs | 0.95× | 32.0 MB | 16.0 MB | yes |
| `remainder` | 2048x2048 | 854 µs | 825 µs | 0.97× | 718 µs | 704 µs | 0.98× | 32.0 MB | 16.0 MB | yes |
| `floor_div` | 2048x2048 | 863 µs | 902 µs | **1.05×** | 733 µs | 729 µs | 0.99× | 32.0 MB | 16.0 MB | yes |
| `eq` | 2048x2048 | 1.80 ms | 1.75 ms | 0.97× | 1.71 ms | 1.66 ms | 0.97× | 84.0 MB | 4.0 MB | yes |
| `ne` | 2048x2048 | 461 µs | 468 µs | **1.02×** | 339 µs | 302 µs | 0.89× | 4.0 MB | 4.0 MB | yes |
| `lt` | 2048x2048 | 448 µs | 457 µs | **1.02×** | 304 µs | 308 µs | **1.01×** | 4.0 MB | 4.0 MB | yes |
| `le` | 2048x2048 | 447 µs | 444 µs | 0.99× | 340 µs | 313 µs | 0.92× | 4.0 MB | 4.0 MB | yes |
| `gt` | 2048x2048 | 444 µs | 459 µs | **1.04×** | 319 µs | 337 µs | **1.06×** | 4.0 MB | 4.0 MB | yes |
| `ge` | 2048x2048 | 434 µs | 470 µs | **1.08×** | 300 µs | 338 µs | **1.13×** | 4.0 MB | 4.0 MB | yes |
| `logical_and` | 2048x2048 | 276 µs | 240 µs | 0.87× | 146 µs | 88.3 µs | 0.61× | 4.0 MB | 4.0 MB | yes |
| `logical_or` | 2048x2048 | 270 µs | 253 µs | 0.93× | 137 µs | 101 µs | 0.74× | 4.0 MB | 4.0 MB | yes |
| `logical_xor` | 2048x2048 | 278 µs | 262 µs | 0.94× | 140 µs | 92.9 µs | 0.66× | 4.0 MB | 4.0 MB | yes |
| `logical_not` | 2048x2048 | 286 µs | 162 µs | 0.57× | 128 µs | 54.1 µs | 0.42× | 4.0 MB | 4.0 MB | yes |
| `where` | 2048x2048 | 626 µs | 612 µs | 0.98× | 457 µs | 463 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `axpy` | 2048x2048 | 560 µs | 526 µs | 0.94× | 426 µs | 438 µs | **1.03×** | 16.0 MB | 16.0 MB | yes |
| `bias_add` | 2048x2048 | 414 µs | 454 µs | **1.10×** | 257 µs | 266 µs | **1.03×** | 16.0 MB | 16.0 MB | yes |
| `add_n` | 3 x 2048x2048 | 967 µs | 971 µs | **1.00×** | 816 µs | 887 µs | **1.09×** | 32.0 MB | 16.0 MB | yes |
| `prelu` | 2048x2048 | 426 µs | 448 µs | **1.05×** | 272 µs | 266 µs | 0.98× | 16.0 MB | 16.0 MB | yes |
| `bitwise_and` | 2048x2048 i32 | 555 µs | 580 µs | **1.05×** | 438 µs | 412 µs | 0.94× | 16.0 MB | 16.0 MB | yes |
| `bitwise_or` | 2048x2048 i32 | 554 µs | 556 µs | **1.00×** | 402 µs | 397 µs | 0.99× | 16.0 MB | 16.0 MB | yes |
| `bitwise_xor` | 2048x2048 i32 | 567 µs | 548 µs | 0.97× | 421 µs | 437 µs | **1.04×** | 16.0 MB | 16.0 MB | yes |
| `bitwise_not` | 2048x2048 i32 | 412 µs | 417 µs | **1.01×** | 267 µs | 266 µs | 1.00× | 16.0 MB | 16.0 MB | yes |
| `shift_left` | 2048x2048 i32 | 559 µs | 548 µs | 0.98× | 437 µs | 400 µs | 0.92× | 16.0 MB | 16.0 MB | yes |
| `shift_right` | 2048x2048 i32 | 548 µs | 568 µs | **1.04×** | 422 µs | 406 µs | 0.96× | 16.0 MB | 16.0 MB | yes |
| `sum` | 2048x2048 | 294 µs | 256 µs | 0.87× | 137 µs | 136 µs | 0.99× | 8 KB | 8 KB | yes |
| `sum_columns` | 2048x2048 | 383 µs | 279 µs | 0.73× | 258 µs | 137 µs | 0.53× | 8 KB | 8 KB | yes |
| `sum_all` | 2048x2048 | 304 µs | 298 µs | 0.98× | 140 µs | 157 µs | **1.11×** | 4 KB | 0 KB | yes |
| `mean` | 2048x2048 | 305 µs | 274 µs | 0.90× | 140 µs | 135 µs | 0.96× | 8 KB | 8 KB | yes |
| `prod` | 2048x2048 | 295 µs | 255 µs | 0.87× | 138 µs | 138 µs | **1.00×** | 8 KB | 8 KB | yes |
| `max` | 2048x2048 | 266 µs | 274 µs | **1.03×** | 142 µs | 136 µs | 0.95× | 8 KB | 8 KB | yes |
| `min` | 2048x2048 | 318 µs | 294 µs | 0.93× | 140 µs | 149 µs | **1.06×** | 8 KB | 8 KB | yes |
| `sum_of_squares` | 2048x2048 | 300 µs | 293 µs | 0.98× | 137 µs | 146 µs | **1.07×** | 8 KB | 8 KB | yes |
| `var` | 2048x2048 | 258 µs | 284 µs | **1.10×** | 135 µs | 141 µs | **1.05×** | 8 KB | 8 KB | yes |
| `std` | 2048x2048 | 298 µs | 267 µs | 0.90× | 134 µs | 142 µs | **1.06×** | 8 KB | 8 KB | yes |
| `norm` | 2048x2048 | 270 µs | 269 µs | 1.00× | 147 µs | 155 µs | **1.06×** | 16 KB | 8 KB | yes |
| `norm_1` | 2048x2048 | 308 µs | 263 µs | 0.85× | 137 µs | 136 µs | 0.99× | 8 KB | 8 KB | yes |
| `logsumexp` | 2048x2048 | 1.03 ms | 932 µs | 0.91× | 889 µs | 872 µs | 0.98× | 32.0 MB | 8 KB | yes |
| `normalize` | 2048x2048 | 617 µs | 575 µs | 0.93× | 481 µs | 400 µs | 0.83× | 16.0 MB | 16.0 MB | yes |
| `argmax` | 2048x2048 | 271 µs | 277 µs | **1.02×** | 151 µs | 138 µs | 0.91× | 16 KB | 16 KB | yes |
| `argmin` | 2048x2048 | 276 µs | 295 µs | **1.07×** | 143 µs | 138 µs | 0.96× | 16 KB | 16 KB | yes |
| `cumsum` | 2048x2048 | 582 µs | 438 µs | 0.75× | 434 µs | 269 µs | 0.62× | 16.0 MB | 16.0 MB | yes |
| `cumprod` | 2048x2048 | 555 µs | 410 µs | 0.74× | 419 µs | 302 µs | 0.72× | 16.0 MB | 16.0 MB | yes |
| `any` | 2048x2048 | 232 µs | 118 µs | 0.51× | 99.8 µs | 17.7 µs | 0.18× | 2 KB | 2 KB | yes |
| `all` | 2048x2048 | 214 µs | 145 µs | 0.68× | 99.9 µs | 20.4 µs | 0.20× | 2 KB | 2 KB | yes |
| `softmax` | 2048x2048 | 463 µs | 621 µs | **1.34×** | 301 µs | 527 µs | **1.75×** | 16.0 MB | 16.0 MB | yes |
| `log_softmax` | 2048x2048 | 458 µs | 658 µs | **1.44×** | 304 µs | 531 µs | **1.75×** | 16.0 MB | 16.0 MB | yes |
| `softmax_columns` | 2048x2048 | 1.48 ms | 578 µs | 0.39× | 1.38 ms | 422 µs | 0.31× | 32.0 MB | 16.0 MB | yes |
| `sum_to_shape` | 2048x2048 | 391 µs | 276 µs | 0.71× | 258 µs | 139 µs | 0.54× | 8 KB | 8 KB | yes |
| `asum` | 16777216 | 722 µs | 710 µs | 0.98× | 596 µs | 544 µs | 0.91× | 4 KB | 0 KB | yes |
| `nrm2` | 16777216 | 769 µs | 744 µs | 0.97× | 563 µs | 530 µs | 0.94× | 4 KB | 0 KB | yes |
| `scal` | 16777216 | 1.26 ms | 1.23 ms | 0.98× | 1.08 ms | 1.11 ms | **1.02×** | 64.0 MB | 64.0 MB | yes |
| `matvec` | 4096x4096 | 687 µs | 730 µs | **1.06×** | 586 µs | 558 µs | 0.95× | 16 KB | 16 KB | yes |
| `gemv_trans` | 4096x4096 | 709 µs | 706 µs | 0.99× | 617 µs | 580 µs | 0.94× | 16 KB | 16 KB | yes |
| `ger` | 4096x4096 | 1.25 ms | 1.25 ms | 0.99× | 1.12 ms | 1.15 ms | **1.03×** | 64.0 MB | 64.0 MB | yes |
| `gemm_strided_batched` | 64 x 256x256x256 | 952 µs | 801 µs | 0.84× | 751 µs | 627 µs | 0.83× | 16.0 MB | 16.0 MB | yes |
| `transpose` | 2048x2048 | 459 µs | 479 µs | **1.04×** | 310 µs | 365 µs | **1.18×** | 16.0 MB | 16.0 MB | yes |
| `permute` | 32x64x32x64 | 456 µs | 448 µs | 0.98× | 279 µs | 272 µs | 0.98× | 16.0 MB | 16.0 MB | yes |
| `concat` | 2 x 2048x2048 | 654 µs | 710 µs | **1.08×** | 507 µs | 584 µs | **1.15×** | 32.0 MB | 32.0 MB | yes |
| `stack` | 2 x 2048x2048 | 660 µs | 695 µs | **1.05×** | 505 µs | 531 µs | **1.05×** | 32.0 MB | 32.0 MB | yes |
| `flip` | 2048x2048 | 387 µs | 434 µs | **1.12×** | 255 µs | 268 µs | **1.05×** | 16.0 MB | 16.0 MB | yes |
| `roll` | 2048x2048 | 437 µs | 445 µs | **1.02×** | 262 µs | 270 µs | **1.03×** | 16.0 MB | 16.0 MB | yes |
| `pad` | 2048x2048 | 558 µs | 435 µs | 0.78× | 419 µs | 288 µs | 0.69× | 16.0 MB | 16.5 MB | yes |
| `pad_reflect` | 2048x2048 | 1.13 ms | 425 µs | 0.37× | 555 µs | 290 µs | 0.52× | 32.1 MB | 16.5 MB | yes |
| `repeat` | 1024x1024 x (2, 2) | 409 µs | 359 µs | 0.88× | 249 µs | 169 µs | 0.68× | 16.0 MB | 16.0 MB | yes |
| `tril` | 2048x2048 | 418 µs | 342 µs | 0.82× | 266 µs | 199 µs | 0.75× | 16.0 MB | 16.0 MB | yes |
| `triu` | 2048x2048 | 412 µs | 359 µs | 0.87× | 220 µs | 211 µs | 0.96× | 16.0 MB | 16.0 MB | yes |
| `gather` | 2048x2048 | 745 µs | 987 µs | **1.33×** | 569 µs | 853 µs | **1.50×** | 16.0 MB | 16.0 MB | yes |
| `index_select` | 2048x2048, 1024 rows | 289 µs | 356 µs | **1.23×** | 143 µs | 153 µs | **1.07×** | 8.0 MB | 8.0 MB | yes |
| `diagonal` | 2048x2048 | 99.1 µs | 109 µs | **1.10×** | 9.4 µs | 11.0 µs | **1.18×** | 8 KB | 8 KB | yes |
| `depth_to_space` | 8x256x64x64, block 2 | 779 µs | 945 µs | **1.21×** | 556 µs | 579 µs | **1.04×** | 32.0 MB | 32.0 MB | yes |
| `space_to_depth` | 8x64x128x128, block 2 | 835 µs | 712 µs | 0.85× | 604 µs | 531 µs | 0.88× | 32.0 MB | 32.0 MB | yes |
| `embedding` | 50000x256, 16384 ids | 430 µs | 442 µs | **1.03×** | 281 µs | 271 µs | 0.97× | 16.0 MB | 16.0 MB | yes |
| `one_hot` | 65536 ids, 1000 classes | 4.62 ms | 4.26 ms | 0.92× | 4.47 ms | 4.10 ms | 0.92× | 500.0 MB | 504.0 MB | yes |
| `scatter` | 2048x2048 | 1.19 ms | 1.47 ms | **1.23×** | 1.01 ms | 1.13 ms | **1.13×** | 16.0 MB | 16.0 MB | yes |
| `scatter_reduce_sum` | 2048x2048 | 1.16 ms | 1.54 ms | **1.33×** | 971 µs | 1.36 ms | **1.41×** | 16.0 MB | 16.0 MB | yes |
| `index_put_accumulate` | 4M + 1M values | 1.83 ms | 1.60 ms | 0.88× | 1.67 ms | 1.38 ms | 0.83× | 40.0 MB | 16.0 MB | yes |
| `masked_select` | 2048x2048 | 2.51 ms | 1.31 ms | 0.52× | 2.41 ms | 1.15 ms | 0.48× | 40.0 MB | 8.0 MB | yes |
| `masked_scatter` | 2048x2048 | 3.96 ms | 2.28 ms | 0.58× | 3.85 ms | 2.15 ms | 0.56× | 128.0 MB | 16.0 MB | yes |
| `nonzero` | 2048x2048 | 2.76 ms | 814 µs | 0.30× | 2.57 ms | 677 µs | 0.26× | 68.0 MB | 32.0 MB | yes |
| `unique` | 1M in [0, 4096) | 3.13 ms | 3.00 ms | 0.96× | 3.01 ms | 2.90 ms | 0.96× | 50.3 MB | 32 KB | yes |
| `arange` | 16777216 | 836 µs | 717 µs | 0.86× | 607 µs | 508 µs | 0.84× | 64.0 MB | 64.0 MB | yes |
| `full_like` | 2048x2048 | 327 µs | 289 µs | 0.88× | 152 µs | 132 µs | 0.87× | 16.0 MB | 16.0 MB | yes |
| `slice_scatter` | 2048x2048 | 827 µs | 831 µs | **1.00×** | 684 µs | 621 µs | 0.91× | 16.0 MB | 16.0 MB | yes |
| `select_scatter` | 2048x2048 | 437 µs | 446 µs | **1.02×** | 272 µs | 265 µs | 0.97× | 16.0 MB | 16.0 MB | yes |
| `diagonal_scatter` | 2048x2048 | 444 µs | 443 µs | 1.00× | 283 µs | 267 µs | 0.94× | 16.0 MB | 16.0 MB | yes |
| `sort` | 2048x2048 | 5.74 ms | 1.28 ms | 0.22× | 5.52 ms | 1.04 ms | 0.19× | 80.0 MB | 16.0 MB | yes |
| `sort_flat` | 1M | 2.45 ms | 1.58 ms | 0.64× | 2.19 ms | 1.33 ms | 0.61× | 28.1 MB | 4.0 MB | yes |
| `argsort` | 2048x2048 | 5.75 ms | 1.28 ms | 0.22× | 5.53 ms | 1.04 ms | 0.19× | 80.0 MB | 32.0 MB | yes |
| `searchsorted` | 65536 sorted, 1M values | 479 µs | 538 µs | **1.12×** | 309 µs | 354 µs | **1.14×** | 8.0 MB | 8.0 MB | yes |
| `bucketize` | 1M values, 1024 boundaries | 317 µs | 402 µs | **1.27×** | 142 µs | 216 µs | **1.52×** | 8.0 MB | 8.0 MB | yes |
| `unsorted_segment_sum` | 4M into 1024 | 3.39 ms | 850 µs | 0.25× | 3.19 ms | 638 µs | 0.20× | 4 KB | 4 KB | yes |
| `unsorted_segment_max` | 4M into 1024 | 718 µs | 1.13 ms | **1.58×** | 562 µs | 924 µs | **1.64×** | 4 KB | 4 KB | yes |
| `segment_sum` | 4M into 1024 sorted | 836 µs | 2.84 ms | **3.40×** | 738 µs | 2.61 ms | **3.54×** | 4.0 MB | 4 KB | yes |
| `layer_norm` | 8192x1024 | 749 µs | 749 µs | **1.00×** | 588 µs | 517 µs | 0.88× | 32.0 MB | 32.0 MB | yes |
| `rms_norm` | 8192x1024 | 734 µs | 738 µs | **1.01×** | 590 µs | 516 µs | 0.87× | 32.0 MB | 32.0 MB | yes |
| `group_norm` | 32x64x32x32, 8 groups | 316 µs | 320 µs | **1.01×** | 149 µs | 130 µs | 0.87× | 8.0 MB | 8.0 MB | yes |
| `instance_norm` | 32x64x32x32 | 307 µs | 499 µs | **1.63×** | 149 µs | 292 µs | **1.97×** | 8.0 MB | 8.0 MB | yes |
| `batch_norm` | 32x64x32x32, training | 1.56 ms | 383 µs | 0.25× | 1.39 ms | 172 µs | 0.12× | 24.0 MB | 8.0 MB | yes |
| `mse_loss` | 2048x2048 | 983 µs | 724 µs | 0.74× | 821 µs | 505 µs | 0.61× | 32.0 MB | 0 KB | yes |
| `huber_loss` | 2048x2048 | 1.03 ms | 720 µs | 0.70× | 811 µs | 499 µs | 0.62× | 32.0 MB | 0 KB | yes |
| `smooth_l1_loss` | 2048x2048 | 980 µs | 719 µs | 0.73× | 820 µs | 500 µs | 0.61× | 32.0 MB | 0 KB | yes |
| `bce_with_logits` | 2048x2048 | 1.01 ms | 1.86 ms | **1.84×** | 895 µs | 1.62 ms | **1.82×** | 32.0 MB | 0 KB | yes |
| `kl_div` | 8192x1000 | 1.24 ms | 2.44 ms | **1.97×** | 1.07 ms | 2.22 ms | **2.07×** | 31.3 MB | 0 KB | yes |
| `cross_entropy` | 8192x1000 | 695 µs | 928 µs | **1.34×** | 586 µs | 698 µs | **1.19×** | 31.3 MB | 0 KB | yes |
| `nll_loss` | 8192x1000 | 146 µs | 160 µs | **1.09×** | 26.2 µs | 23.3 µs | 0.89× | 64 KB | 0 KB | yes |
| `accuracy` | 8192x1000 | 486 µs | 392 µs | 0.81× | 367 µs | 264 µs | 0.72× | 168 KB | 0 KB | yes |
| `attention` | 8x8x1024x64 | 6.11 ms | 5.77 ms | 0.94× | 6.08 ms | 5.53 ms | 0.91× | 16.0 MB | 16.0 MB | yes |
| `attention_causal` | 8x8x1024x64 | 3.57 ms | 3.21 ms | 0.90× | 3.31 ms | 2.96 ms | 0.90× | 16.0 MB | 16.0 MB | yes |
| `lstm_cell` | 256x512 | 1.24 ms | 717 µs | 0.58× | 1.09 ms | 427 µs | 0.39× | 10.0 MB | 1.0 MB | yes |
| `gru_cell` | 256x512 | 545 µs | 566 µs | **1.04×** | 384 µs | 318 µs | 0.83× | 6.0 MB | 512 KB | yes |
| `rnn_cell` | 256x512 | 377 µs | 335 µs | 0.89× | 240 µs | 126 µs | 0.53× | 2.0 MB | 512 KB | yes |
| `conv2d` | 16x64x56x56, 64 3x3 | 1.88 ms | 995 µs | 0.53× | 1.51 ms | 749 µs | 0.49× | 12.2 MB | 12.2 MB | yes |
| `conv2d_stride2` | 16x64x56x56, 128 3x3 /2 | 1.11 ms | 792 µs | 0.71× | 803 µs | 591 µs | 0.74× | 6.1 MB | 6.1 MB | yes |
| `conv2d_depthwise` | 16x64x56x56, 3x3 | 434 µs | 456 µs | **1.05×** | 312 µs | 253 µs | 0.81× | 12.2 MB | 12.2 MB | yes |
| `conv1d` | 16x128x1024, 128 k3 | 1.09 ms | 665 µs | 0.61× | 736 µs | 422 µs | 0.57× | 8.0 MB | 8.0 MB | yes |
| `conv_transpose2d` | 16x64x28x28, 32 4x4 /2 | 1.08 ms | 1.20 ms | **1.11×** | 853 µs | 944 µs | **1.11×** | 6.1 MB | 6.1 MB | yes |
| `conv_transpose1d` | 16x128x512, 64 k4 /2 | 436 µs | 780 µs | **1.79×** | 321 µs | 533 µs | **1.66×** | 4.0 MB | 4.0 MB | yes |
| `max_pool2d` | 16x64x112x112, 2x2 | 711 µs | 721 µs | **1.01×** | 509 µs | 505 µs | 0.99× | 12.2 MB | 12.2 MB | yes |
| `max_pool2d_3x3` | 16x64x112x112, 3x3 /2 | 767 µs | 717 µs | 0.93× | 539 µs | 506 µs | 0.94× | 12.2 MB | 12.2 MB | yes |
| `max_pool2d_with_indices` | 16x64x112x112, 2x2 | 1.58 ms | 925 µs | 0.58× | 1.37 ms | 683 µs | 0.50× | 73.5 MB | 36.8 MB | yes |
| `avg_pool2d` | 16x64x112x112, 2x2 | 681 µs | 725 µs | **1.06×** | 633 µs | 503 µs | 0.79× | 12.2 MB | 12.2 MB | yes |
| `adaptive_avg_pool2d` | 16x64x56x56 to 7x7 | 260 µs | 275 µs | **1.06×** | 113 µs | 119 µs | **1.06×** | 196 KB | 196 KB | yes |
| `global_avg_pool2d` | 16x64x56x56 | 244 µs | 267 µs | **1.09×** | 111 µs | 105 µs | 0.95× | 4 KB | 4 KB | yes |
| `global_max_pool2d` | 16x64x56x56 | 245 µs | 257 µs | **1.05×** | 113 µs | 117 µs | **1.04×** | 4 KB | 4 KB | yes |
| `upsample_nearest2d` | 16x64x56x56 to 112 | 1.14 ms | 773 µs | 0.68× | 996 µs | 559 µs | 0.56× | 49.0 MB | 49.0 MB | yes |
| `upsample_bilinear2d` | 16x64x56x56 to 112 | 1.37 ms | 784 µs | 0.57× | 1.24 ms | 562 µs | 0.45× | 49.0 MB | 49.0 MB | yes |
| `einsum` | bij,bjk->bik 32x256 | 552 µs | 521 µs | 0.94× | 403 µs | 332 µs | 0.82× | 8.0 MB | 8.0 MB | yes |
| `pairwise_squared_distances` | 4096x128, 4096x128 | 4.06 ms | 4.73 ms | **1.17×** | 4.00 ms | 4.50 ms | **1.12×** | 192.0 MB | 64.0 MB | yes |
| `sgd_momentum` | 4M | 977 µs | 996 µs | **1.02×** | 859 µs | 753 µs | 0.88× | 32.0 MB | 32.0 MB | yes |
| `adam` | 4M | 2.55 ms | 2.49 ms | 0.98× | 2.56 ms | 2.24 ms | 0.87× | 80.0 MB | 48.0 MB | yes |
| `adamw` | 4M | 2.79 ms | 2.76 ms | 0.99× | 2.85 ms | 2.52 ms | 0.89× | 96.0 MB | 48.0 MB | yes |
| `clip_grad_norm` | 4 x 1M | 1.16 ms | 626 µs | 0.54× | 1.06 ms | 434 µs | 0.41× | 16.0 MB | 16.0 MB | yes |
| `uniform` | 2048x2048 | 278 µs | 308 µs | **1.11×** | 137 µs | 141 µs | **1.03×** | 16.0 MB | 16.0 MB | yes |
| `normal` | 2048x2048 | 371 µs | 318 µs | 0.86× | 204 µs | 148 µs | 0.72× | 16.0 MB | 16.0 MB | yes |
| `bernoulli` | 2048x2048 | 269 µs | 248 µs | 0.92× | 106 µs | 81.8 µs | 0.77× | 4.0 MB | 4.0 MB | yes |
| `randperm` | 1M | 5.64 ms | 1.46 ms | 0.26× | 5.48 ms | 1.20 ms | 0.22× | 48.1 MB | 8.0 MB | yes |
| `dropout` | 2048x2048 | 838 µs | 485 µs | 0.58× | 712 µs | 304 µs | 0.43× | 36.0 MB | 16.0 MB | **no** (2.0974e+06 vs 2.09519e+06) |
| `xavier_uniform` | 4096x1024 | 306 µs | 308 µs | **1.01×** | 157 µs | 145 µs | 0.93× | 16.0 MB | 16.0 MB | yes |
| `kaiming_normal` | 4096x1024 | 382 µs | 318 µs | 0.83× | 206 µs | 147 µs | 0.72× | 16.0 MB | 16.0 MB | yes |

### Ours on `vulkan:0` against torch `mps`

| Case | Shape | Ours | PyTorch | Speed (torch time / ours) | Streamed: ours | Streamed: PyTorch | Streamed: speed | Ours: memory | PyTorch: memory | Same result |
|---|---|---|---|---|---|---|---|---|---|---|
| `abs` | 2048x2048 | 495 µs | 414 µs | 0.84× | 283 µs | 266 µs | 0.94× | 16.0 MB | 16.0 MB | yes |
| `neg` | 2048x2048 | 492 µs | 413 µs | 0.84× | 270 µs | 306 µs | **1.14×** | 16.0 MB | 16.0 MB | yes |
| `square` | 2048x2048 | 489 µs | 398 µs | 0.81× | 267 µs | 269 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `sign` | 2048x2048 | 488 µs | 415 µs | 0.85× | 265 µs | 288 µs | **1.09×** | 16.0 MB | 16.0 MB | yes |
| `ceil` | 2048x2048 | 793 µs | 702 µs | 0.89× | 513 µs | 558 µs | **1.09×** | 32.0 MB | 16.0 MB | yes |
| `floor` | 2048x2048 | 504 µs | 408 µs | 0.81× | 277 µs | 262 µs | 0.94× | 16.0 MB | 16.0 MB | yes |
| `round` | 2048x2048 | 492 µs | 442 µs | 0.90× | 265 µs | 265 µs | **1.00×** | 16.0 MB | 16.0 MB | yes |
| `trunc` | 2048x2048 | 481 µs | 412 µs | 0.86× | 265 µs | 271 µs | **1.02×** | 16.0 MB | 16.0 MB | yes |
| `exp` | 2048x2048 | 536 µs | 416 µs | 0.78× | 291 µs | 265 µs | 0.91× | 16.0 MB | 16.0 MB | yes |
| `expm1` | 2048x2048 | 490 µs | 426 µs | 0.87× | 266 µs | 269 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `sin` | 2048x2048 | 475 µs | 410 µs | 0.86× | 311 µs | 266 µs | 0.86× | 16.0 MB | 16.0 MB | yes |
| `cos` | 2048x2048 | 492 µs | 414 µs | 0.84× | 264 µs | 265 µs | **1.00×** | 16.0 MB | 16.0 MB | yes |
| `tan` | 2048x2048 | 497 µs | 410 µs | 0.83× | 265 µs | 270 µs | **1.02×** | 16.0 MB | 16.0 MB | yes |
| `tanh` | 2048x2048 | 496 µs | 418 µs | 0.84× | 265 µs | 274 µs | **1.03×** | 16.0 MB | 16.0 MB | yes |
| `sinh` | 2048x2048 | 488 µs | 411 µs | 0.84× | 264 µs | 266 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `cosh` | 2048x2048 | 497 µs | 413 µs | 0.83× | 266 µs | 314 µs | **1.18×** | 16.0 MB | 16.0 MB | yes |
| `asin` | 2048x2048 | 481 µs | 433 µs | 0.90× | 274 µs | 266 µs | 0.97× | 16.0 MB | 16.0 MB | yes |
| `acos` | 2048x2048 | 483 µs | 412 µs | 0.85× | 265 µs | 269 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `atan` | 2048x2048 | 468 µs | 449 µs | 0.96× | 260 µs | 266 µs | **1.02×** | 16.0 MB | 16.0 MB | yes |
| `asinh` | 2048x2048 | 492 µs | 429 µs | 0.87× | 265 µs | 267 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `atanh` | 2048x2048 | 491 µs | 408 µs | 0.83× | 273 µs | 261 µs | 0.96× | 16.0 MB | 16.0 MB | yes |
| `erf` | 2048x2048 | 493 µs | 435 µs | 0.88× | 265 µs | 312 µs | **1.18×** | 16.0 MB | 16.0 MB | yes |
| `sigmoid` | 2048x2048 | 511 µs | 399 µs | 0.78× | 279 µs | 269 µs | 0.97× | 16.0 MB | 16.0 MB | yes |
| `relu` | 2048x2048 | 462 µs | 432 µs | 0.93× | 283 µs | 266 µs | 0.94× | 16.0 MB | 16.0 MB | yes |
| `relu6` | 2048x2048 | 486 µs | 403 µs | 0.83× | 264 µs | 261 µs | 0.99× | 16.0 MB | 16.0 MB | yes |
| `leaky_relu` | 2048x2048 | 464 µs | 421 µs | 0.91× | 269 µs | 264 µs | 0.98× | 16.0 MB | 16.0 MB | yes |
| `elu` | 2048x2048 | 494 µs | 433 µs | 0.88× | 274 µs | 264 µs | 0.97× | 16.0 MB | 16.0 MB | yes |
| `selu` | 2048x2048 | 497 µs | 409 µs | 0.82× | 264 µs | 262 µs | 0.99× | 16.0 MB | 16.0 MB | yes |
| `celu` | 2048x2048 | 505 µs | 414 µs | 0.82× | 268 µs | 273 µs | **1.02×** | 16.0 MB | 16.0 MB | yes |
| `gelu` | 2048x2048 | 524 µs | 432 µs | 0.82× | 300 µs | 266 µs | 0.88× | 16.0 MB | 16.0 MB | yes |
| `gelu_tanh` | 2048x2048 | 488 µs | 419 µs | 0.86× | 271 µs | 290 µs | **1.07×** | 16.0 MB | 16.0 MB | yes |
| `silu` | 2048x2048 | 495 µs | 426 µs | 0.86× | 281 µs | 272 µs | 0.97× | 16.0 MB | 16.0 MB | yes |
| `mish` | 2048x2048 | 513 µs | 428 µs | 0.83× | 277 µs | 272 µs | 0.98× | 16.0 MB | 16.0 MB | yes |
| `softplus` | 2048x2048 | 494 µs | 417 µs | 0.84× | 265 µs | 270 µs | **1.02×** | 16.0 MB | 16.0 MB | yes |
| `softsign` | 2048x2048 | 494 µs | 1.10 ms | **2.22×** | 268 µs | 971 µs | **3.62×** | 16.0 MB | 16.0 MB | yes |
| `hardsigmoid` | 2048x2048 | 491 µs | 418 µs | 0.85× | 266 µs | 278 µs | **1.05×** | 16.0 MB | 16.0 MB | yes |
| `hardswish` | 2048x2048 | 499 µs | 426 µs | 0.85× | 268 µs | 267 µs | 1.00× | 16.0 MB | 16.0 MB | yes |
| `hardtanh` | 2048x2048 | 494 µs | 425 µs | 0.86× | 265 µs | 263 µs | 0.99× | 16.0 MB | 16.0 MB | yes |
| `hardshrink` | 2048x2048 | 528 µs | 436 µs | 0.83× | 264 µs | 266 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `softshrink` | 2048x2048 | 489 µs | 411 µs | 0.84× | 265 µs | 266 µs | **1.00×** | 16.0 MB | 16.0 MB | yes |
| `thresholded_relu` | 2048x2048 | 494 µs | 420 µs | 0.85× | 266 µs | 269 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `squared_relu` | 2048x2048 | 491 µs | 707 µs | **1.44×** | 265 µs | 551 µs | **2.08×** | 16.0 MB | 16.0 MB | yes |
| `isnan` | 2048x2048 | 407 µs | 314 µs | 0.77× | 178 µs | 174 µs | 0.98× | 4.0 MB | 4.0 MB | yes |
| `isinf` | 2048x2048 | 416 µs | 564 µs | **1.35×** | 192 µs | 452 µs | **2.35×** | 4.0 MB | 4.0 MB | yes |
| `copy` | 2048x2048 | 498 µs | 414 µs | 0.83× | 270 µs | 265 µs | 0.98× | 16.0 MB | 16.0 MB | yes |
| `cast_i32` | 2048x2048 | 793 µs | 728 µs | 0.92× | 508 µs | 538 µs | **1.06×** | 32.0 MB | 16.0 MB | yes |
| `clamp` | 2048x2048 | 492 µs | 417 µs | 0.85× | 264 µs | 264 µs | **1.00×** | 16.0 MB | 16.0 MB | yes |
| `log` | 2048x2048 | 492 µs | 423 µs | 0.86× | 264 µs | 394 µs | **1.49×** | 16.0 MB | 16.0 MB | yes |
| `log2` | 2048x2048 | 497 µs | 637 µs | **1.28×** | 265 µs | 340 µs | **1.28×** | 16.0 MB | 16.0 MB | yes |
| `log10` | 2048x2048 | 491 µs | 410 µs | 0.84× | 266 µs | 269 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `log1p` | 2048x2048 | 481 µs | 439 µs | 0.91× | 271 µs | 265 µs | 0.98× | 16.0 MB | 16.0 MB | yes |
| `sqrt` | 2048x2048 | 476 µs | 438 µs | 0.92× | 264 µs | 262 µs | 0.99× | 16.0 MB | 16.0 MB | yes |
| `rsqrt` | 2048x2048 | 496 µs | 435 µs | 0.88× | 267 µs | 266 µs | 1.00× | 16.0 MB | 16.0 MB | yes |
| `reciprocal` | 2048x2048 | 490 µs | 438 µs | 0.89× | 288 µs | 274 µs | 0.95× | 16.0 MB | 16.0 MB | yes |
| `acosh` | 2048x2048 | 496 µs | 439 µs | 0.89× | 265 µs | 266 µs | **1.00×** | 16.0 MB | 16.0 MB | yes |
| `add` | 2048x2048 | 622 µs | 545 µs | 0.88× | 433 µs | 393 µs | 0.91× | 16.0 MB | 16.0 MB | yes |
| `sub` | 2048x2048 | 632 µs | 564 µs | 0.89× | 406 µs | 394 µs | 0.97× | 16.0 MB | 16.0 MB | yes |
| `mul` | 2048x2048 | 672 µs | 580 µs | 0.86× | 413 µs | 400 µs | 0.97× | 16.0 MB | 16.0 MB | yes |
| `div` | 2048x2048 | 638 µs | 572 µs | 0.90× | 388 µs | 394 µs | **1.02×** | 16.0 MB | 16.0 MB | yes |
| `maximum` | 2048x2048 | 628 µs | 559 µs | 0.89× | 395 µs | 394 µs | 1.00× | 16.0 MB | 16.0 MB | yes |
| `minimum` | 2048x2048 | 633 µs | 545 µs | 0.86× | 398 µs | 396 µs | 0.99× | 16.0 MB | 16.0 MB | yes |
| `pow` | 2048x2048 | 748 µs | 591 µs | 0.79× | 453 µs | 398 µs | 0.88× | 16.0 MB | 16.0 MB | yes |
| `atan2` | 2048x2048 | 625 µs | 568 µs | 0.91× | 387 µs | 395 µs | **1.02×** | 16.0 MB | 16.0 MB | yes |
| `fmod` | 2048x2048 | 913 µs | 864 µs | 0.95× | 637 µs | 653 µs | **1.03×** | 32.0 MB | 16.0 MB | yes |
| `remainder` | 2048x2048 | 923 µs | 873 µs | 0.95× | 643 µs | 653 µs | **1.02×** | 32.0 MB | 16.0 MB | yes |
| `floor_div` | 2048x2048 | 918 µs | 901 µs | 0.98× | 643 µs | 687 µs | **1.07×** | 32.0 MB | 16.0 MB | yes |
| `eq` | 2048x2048 | 1.84 ms | 1.76 ms | 0.95× | 1.55 ms | 1.59 ms | **1.02×** | 84.0 MB | 4.0 MB | yes |
| `ne` | 2048x2048 | 523 µs | 451 µs | 0.86× | 297 µs | 296 µs | 1.00× | 4.0 MB | 4.0 MB | yes |
| `lt` | 2048x2048 | 534 µs | 464 µs | 0.87× | 305 µs | 304 µs | 1.00× | 4.0 MB | 4.0 MB | yes |
| `le` | 2048x2048 | 500 µs | 464 µs | 0.93× | 297 µs | 299 µs | **1.01×** | 4.0 MB | 4.0 MB | yes |
| `gt` | 2048x2048 | 536 µs | 461 µs | 0.86× | 307 µs | 297 µs | 0.97× | 4.0 MB | 4.0 MB | yes |
| `ge` | 2048x2048 | 533 µs | 467 µs | 0.88× | 304 µs | 299 µs | 0.98× | 4.0 MB | 4.0 MB | yes |
| `logical_and` | 2048x2048 | 393 µs | 268 µs | 0.68× | 160 µs | 90.3 µs | 0.56× | 4.0 MB | 4.0 MB | yes |
| `logical_or` | 2048x2048 | 391 µs | 262 µs | 0.67× | 158 µs | 97.8 µs | 0.62× | 4.0 MB | 4.0 MB | yes |
| `logical_xor` | 2048x2048 | 385 µs | 243 µs | 0.63× | 153 µs | 91.5 µs | 0.60× | 4.0 MB | 4.0 MB | yes |
| `logical_not` | 2048x2048 | 377 µs | 170 µs | 0.45× | 145 µs | 53.5 µs | 0.37× | 4.0 MB | 4.0 MB | yes |
| `where` | 2048x2048 | 699 µs | 625 µs | 0.89× | 421 µs | 434 µs | **1.03×** | 16.0 MB | 16.0 MB | yes |
| `axpy` | 2048x2048 | 628 µs | 565 µs | 0.90× | 404 µs | 390 µs | 0.97× | 16.0 MB | 16.0 MB | yes |
| `bias_add` | 2048x2048 | 486 µs | 434 µs | 0.89× | 274 µs | 270 µs | 0.98× | 16.0 MB | 16.0 MB | yes |
| `add_n` | 3 x 2048x2048 | 1.05 ms | 1.00 ms | 0.95× | 758 µs | 775 µs | **1.02×** | 32.0 MB | 16.0 MB | yes |
| `prelu` | 2048x2048 | 501 µs | 429 µs | 0.86× | 281 µs | 264 µs | 0.94× | 16.0 MB | 16.0 MB | yes |
| `bitwise_and` | 2048x2048 i32 | 624 µs | 557 µs | 0.89× | 388 µs | 388 µs | **1.00×** | 16.0 MB | 16.0 MB | yes |
| `bitwise_or` | 2048x2048 i32 | 626 µs | 564 µs | 0.90× | 386 µs | 388 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `bitwise_xor` | 2048x2048 i32 | 621 µs | 551 µs | 0.89× | 386 µs | 390 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `bitwise_not` | 2048x2048 i32 | 493 µs | 431 µs | 0.87× | 265 µs | 260 µs | 0.98× | 16.0 MB | 16.0 MB | yes |
| `shift_left` | 2048x2048 i32 | 627 µs | 562 µs | 0.90× | 392 µs | 388 µs | 0.99× | 16.0 MB | 16.0 MB | yes |
| `shift_right` | 2048x2048 i32 | 630 µs | 569 µs | 0.90× | 392 µs | 395 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `sum` | 2048x2048 | 361 µs | 291 µs | 0.81× | 144 µs | 135 µs | 0.94× | 8 KB | 8 KB | yes |
| `sum_columns` | 2048x2048 | 472 µs | 300 µs | 0.64× | 286 µs | 141 µs | 0.49× | 8 KB | 8 KB | yes |
| `sum_all` | 2048x2048 | 394 µs | 275 µs | 0.70× | 152 µs | 138 µs | 0.91× | 4 KB | 0 KB | yes |
| `mean` | 2048x2048 | 333 µs | 265 µs | 0.80× | 153 µs | 142 µs | 0.93× | 8 KB | 8 KB | yes |
| `prod` | 2048x2048 | 326 µs | 259 µs | 0.80× | 153 µs | 141 µs | 0.92× | 8 KB | 8 KB | yes |
| `max` | 2048x2048 | 365 µs | 262 µs | 0.72× | 146 µs | 138 µs | 0.95× | 8 KB | 8 KB | yes |
| `min` | 2048x2048 | 334 µs | 278 µs | 0.83× | 151 µs | 138 µs | 0.92× | 8 KB | 8 KB | yes |
| `sum_of_squares` | 2048x2048 | 318 µs | 291 µs | 0.91× | 152 µs | 137 µs | 0.90× | 8 KB | 8 KB | yes |
| `var` | 2048x2048 | 339 µs | 275 µs | 0.81× | 147 µs | 140 µs | 0.95× | 8 KB | 8 KB | yes |
| `std` | 2048x2048 | 321 µs | 275 µs | 0.86× | 149 µs | 141 µs | 0.95× | 8 KB | 8 KB | yes |
| `norm` | 2048x2048 | 367 µs | 275 µs | 0.75× | 165 µs | 136 µs | 0.82× | 16 KB | 8 KB | yes |
| `norm_1` | 2048x2048 | 379 µs | 283 µs | 0.75× | 153 µs | 139 µs | 0.91× | 8 KB | 8 KB | yes |
| `logsumexp` | 2048x2048 | 1.13 ms | 976 µs | 0.87× | 948 µs | 847 µs | 0.89× | 32.0 MB | 8 KB | yes |
| `normalize` | 2048x2048 | 756 µs | 620 µs | 0.82× | 485 µs | 437 µs | 0.90× | 16.0 MB | 16.0 MB | yes |
| `argmax` | 2048x2048 | 345 µs | 270 µs | 0.78× | 154 µs | 145 µs | 0.95× | 16 KB | 16 KB | yes |
| `argmin` | 2048x2048 | 364 µs | 290 µs | 0.80× | 145 µs | 140 µs | 0.96× | 16 KB | 16 KB | yes |
| `cumsum` | 2048x2048 | 544 µs | 433 µs | 0.80× | 308 µs | 278 µs | 0.90× | 16.0 MB | 16.0 MB | yes |
| `cumprod` | 2048x2048 | 544 µs | 416 µs | 0.76× | 308 µs | 291 µs | 0.94× | 16.0 MB | 16.0 MB | yes |
| `any` | 2048x2048 | 276 µs | 124 µs | 0.45× | 92.6 µs | 17.5 µs | 0.19× | 2 KB | 2 KB | yes |
| `all` | 2048x2048 | 270 µs | 126 µs | 0.47× | 92.0 µs | 20.7 µs | 0.22× | 2 KB | 2 KB | yes |
| `softmax` | 2048x2048 | 510 µs | 625 µs | **1.23×** | 296 µs | 499 µs | **1.69×** | 16.0 MB | 16.0 MB | yes |
| `log_softmax` | 2048x2048 | 497 µs | 670 µs | **1.35×** | 299 µs | 490 µs | **1.64×** | 16.0 MB | 16.0 MB | yes |
| `softmax_columns` | 2048x2048 | 1.63 ms | 572 µs | 0.35× | 1.47 ms | 424 µs | 0.29× | 32.0 MB | 16.0 MB | yes |
| `sum_to_shape` | 2048x2048 | 438 µs | 271 µs | 0.62× | 277 µs | 144 µs | 0.52× | 8 KB | 8 KB | yes |
| `asum` | 16777216 | 802 µs | 697 µs | 0.87× | 575 µs | 571 µs | 0.99× | 4 KB | 0 KB | yes |
| `nrm2` | 16777216 | 808 µs | 728 µs | 0.90× | 604 µs | 577 µs | 0.96× | 4 KB | 0 KB | yes |
| `scal` | 16777216 | 1.28 ms | 1.22 ms | 0.95× | 988 µs | 1.11 ms | **1.12×** | 64.0 MB | 64.0 MB | yes |
| `matvec` | 4096x4096 | 778 µs | 701 µs | 0.90× | 556 µs | 576 µs | **1.03×** | 16 KB | 16 KB | yes |
| `gemv_trans` | 4096x4096 | 840 µs | 722 µs | 0.86× | 606 µs | 533 µs | 0.88× | 16 KB | 16 KB | yes |
| `ger` | 4096x4096 | 1.28 ms | 1.24 ms | 0.97× | 1.00 ms | 1.08 ms | **1.08×** | 64.0 MB | 64.0 MB | yes |
| `gemm_strided_batched` | 64 x 256x256x256 | 1.29 ms | 850 µs | 0.66× | 1.07 ms | 658 µs | 0.61× | 16.0 MB | 16.0 MB | yes |
| `transpose` | 2048x2048 | 560 µs | 497 µs | 0.89× | 339 µs | 325 µs | 0.96× | 16.0 MB | 16.0 MB | yes |
| `permute` | 32x64x32x64 | 610 µs | 442 µs | 0.73× | 367 µs | 271 µs | 0.74× | 16.0 MB | 16.0 MB | yes |
| `concat` | 2 x 2048x2048 | 809 µs | 729 µs | 0.90× | 530 µs | 562 µs | **1.06×** | 32.0 MB | 32.0 MB | yes |
| `stack` | 2 x 2048x2048 | 804 µs | 743 µs | 0.92× | 556 µs | 521 µs | 0.94× | 32.0 MB | 32.0 MB | yes |
| `flip` | 2048x2048 | 485 µs | 442 µs | 0.91× | 261 µs | 265 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `roll` | 2048x2048 | 521 µs | 446 µs | 0.86× | 289 µs | 271 µs | 0.94× | 16.0 MB | 16.0 MB | yes |
| `pad` | 2048x2048 | 647 µs | 409 µs | 0.63× | 407 µs | 268 µs | 0.66× | 16.0 MB | 16.5 MB | yes |
| `pad_reflect` | 2048x2048 | 842 µs | 418 µs | 0.50× | 600 µs | 271 µs | 0.45× | 32.1 MB | 16.5 MB | yes |
| `repeat` | 1024x1024 x (2, 2) | 619 µs | 317 µs | 0.51× | 374 µs | 170 µs | 0.45× | 16.0 MB | 16.0 MB | yes |
| `tril` | 2048x2048 | 439 µs | 344 µs | 0.78× | 242 µs | 200 µs | 0.82× | 16.0 MB | 16.0 MB | yes |
| `triu` | 2048x2048 | 429 µs | 378 µs | 0.88× | 279 µs | 201 µs | 0.72× | 16.0 MB | 16.0 MB | yes |
| `gather` | 2048x2048 | 798 µs | 1.06 ms | **1.32×** | 515 µs | 870 µs | **1.69×** | 16.0 MB | 16.0 MB | yes |
| `index_select` | 2048x2048, 1024 rows | 397 µs | 299 µs | 0.75× | 155 µs | 109 µs | 0.70× | 8.0 MB | 8.0 MB | yes |
| `diagonal` | 2048x2048 | 187 µs | 105 µs | 0.56× | 15.5 µs | 10.9 µs | 0.70× | 8 KB | 8 KB | yes |
| `depth_to_space` | 8x256x64x64, block 2 | 1.23 ms | 696 µs | 0.57× | 891 µs | 583 µs | 0.65× | 32.0 MB | 32.0 MB | yes |
| `space_to_depth` | 8x64x128x128, block 2 | 1.24 ms | 737 µs | 0.60× | 879 µs | 565 µs | 0.64× | 32.0 MB | 32.0 MB | yes |
| `embedding` | 50000x256, 16384 ids | 527 µs | 418 µs | 0.79× | 285 µs | 326 µs | **1.14×** | 16.0 MB | 16.0 MB | yes |
| `one_hot` | 65536 ids, 1000 classes | 4.05 ms | 4.63 ms | **1.14×** | 3.74 ms | 4.27 ms | **1.14×** | 500.0 MB | 504.0 MB | yes |
| `scatter` | 2048x2048 | 1.02 ms | 1.30 ms | **1.27×** | 768 µs | 1.14 ms | **1.48×** | 16.0 MB | 16.0 MB | yes |
| `scatter_reduce_sum` | 2048x2048 | 1.19 ms | 1.59 ms | **1.33×** | 902 µs | 1.39 ms | **1.54×** | 16.0 MB | 16.0 MB | yes |
| `index_put_accumulate` | 4M + 1M values | 1.85 ms | 1.59 ms | 0.86× | 1.60 ms | 1.45 ms | 0.91× | 40.0 MB | 16.0 MB | yes |
| `masked_select` | 2048x2048 | 2.57 ms | 1.32 ms | 0.51× | 2.30 ms | 1.22 ms | 0.53× | 40.0 MB | 8.0 MB | yes |
| `masked_scatter` | 2048x2048 | 3.95 ms | 2.42 ms | 0.61× | 3.82 ms | 2.24 ms | 0.59× | 128.0 MB | 16.0 MB | yes |
| `nonzero` | 2048x2048 | 2.77 ms | 734 µs | 0.27× | 2.44 ms | 644 µs | 0.26× | 68.0 MB | 32.0 MB | yes |
| `unique` | 1M in [0, 4096) | 3.36 ms | 2.88 ms | 0.86× | 3.12 ms | 2.98 ms | 0.95× | 50.3 MB | 32 KB | yes |
| `arange` | 16777216 | 776 µs | 686 µs | 0.88× | 505 µs | 578 µs | **1.14×** | 64.0 MB | 64.0 MB | yes |
| `full_like` | 2048x2048 | 399 µs | 274 µs | 0.69× | 167 µs | 139 µs | 0.83× | 16.0 MB | 16.0 MB | yes |
| `slice_scatter` | 2048x2048 | 906 µs | 773 µs | 0.85× | 632 µs | 645 µs | **1.02×** | 16.0 MB | 16.0 MB | yes |
| `select_scatter` | 2048x2048 | 510 µs | 419 µs | 0.82× | 273 µs | 274 µs | **1.00×** | 16.0 MB | 16.0 MB | yes |
| `diagonal_scatter` | 2048x2048 | 503 µs | 416 µs | 0.83× | 272 µs | 303 µs | **1.12×** | 16.0 MB | 16.0 MB | yes |
| `sort` | 2048x2048 | 6.93 ms | 1.19 ms | 0.17× | 6.37 ms | 1.08 ms | 0.17× | 80.0 MB | 16.0 MB | yes |
| `sort_flat` | 1M | 2.89 ms | 1.50 ms | 0.52× | 2.54 ms | 1.36 ms | 0.54× | 28.1 MB | 4.0 MB | yes |
| `argsort` | 2048x2048 | 6.73 ms | 1.18 ms | 0.18× | 6.54 ms | 1.09 ms | 0.17× | 80.0 MB | 32.0 MB | yes |
| `searchsorted` | 65536 sorted, 1M values | 555 µs | 502 µs | 0.90× | 318 µs | 358 µs | **1.13×** | 8.0 MB | 8.0 MB | yes |
| `bucketize` | 1M values, 1024 boundaries | 388 µs | 367 µs | 0.94× | 152 µs | 219 µs | **1.44×** | 8.0 MB | 8.0 MB | yes |
| `unsorted_segment_sum` | 4M into 1024 | 3.48 ms | 832 µs | 0.24× | 3.19 ms | 686 µs | 0.22× | 4 KB | 4 KB | yes |
| `unsorted_segment_max` | 4M into 1024 | 806 µs | 1.14 ms | **1.42×** | 537 µs | 976 µs | **1.82×** | 4 KB | 4 KB | yes |
| `segment_sum` | 4M into 1024 sorted | 949 µs | 2.85 ms | **3.00×** | 818 µs | 2.76 ms | **3.38×** | 4.0 MB | 4 KB | yes |
| `layer_norm` | 8192x1024 | 796 µs | 741 µs | 0.93× | 586 µs | 565 µs | 0.96× | 32.0 MB | 32.0 MB | yes |
| `rms_norm` | 8192x1024 | 797 µs | 722 µs | 0.91× | 552 µs | 626 µs | **1.13×** | 32.0 MB | 32.0 MB | yes |
| `group_norm` | 32x64x32x32, 8 groups | 395 µs | 300 µs | 0.76× | 172 µs | 130 µs | 0.76× | 8.0 MB | 8.0 MB | yes |
| `instance_norm` | 32x64x32x32 | 372 µs | 477 µs | **1.28×** | 174 µs | 295 µs | **1.69×** | 8.0 MB | 8.0 MB | yes |
| `batch_norm` | 32x64x32x32, training | 1.64 ms | 350 µs | 0.21× | 1.37 ms | 174 µs | 0.13× | 24.0 MB | 8.0 MB | yes |
| `mse_loss` | 2048x2048 | 1.06 ms | 705 µs | 0.67× | 761 µs | 564 µs | 0.74× | 32.0 MB | 0 KB | yes |
| `huber_loss` | 2048x2048 | 1.06 ms | 727 µs | 0.68× | 776 µs | 552 µs | 0.71× | 32.0 MB | 0 KB | yes |
| `smooth_l1_loss` | 2048x2048 | 1.04 ms | 718 µs | 0.69× | 762 µs | 551 µs | 0.72× | 32.0 MB | 0 KB | yes |
| `bce_with_logits` | 2048x2048 | 1.08 ms | 1.89 ms | **1.74×** | 784 µs | 1.79 ms | **2.28×** | 32.0 MB | 0 KB | yes |
| `kl_div` | 8192x1000 | 1.30 ms | 2.49 ms | **1.92×** | 1.07 ms | 2.44 ms | **2.27×** | 31.3 MB | 0 KB | yes |
| `cross_entropy` | 8192x1000 | 852 µs | 912 µs | **1.07×** | 608 µs | 747 µs | **1.23×** | 31.3 MB | 0 KB | yes |
| `nll_loss` | 8192x1000 | 217 µs | 142 µs | 0.65× | 48.1 µs | 22.2 µs | 0.46× | 64 KB | 0 KB | yes |
| `accuracy` | 8192x1000 | 599 µs | 391 µs | 0.65× | 391 µs | 305 µs | 0.78× | 200 KB | 0 KB | yes |
| `attention` | 8x8x1024x64 | 12.4 ms | 5.97 ms | 0.48× | 12.0 ms | 5.74 ms | 0.48× | 528.0 MB | 16.0 MB | yes |
| `attention_causal` | 8x8x1024x64 | 11.5 ms | 3.21 ms | 0.28× | 11.2 ms | 3.12 ms | 0.28× | 528.0 MB | 16.0 MB | yes |
| `lstm_cell` | 256x512 | 1.89 ms | 700 µs | 0.37× | 1.59 ms | 466 µs | 0.29× | 10.0 MB | 1.0 MB | yes |
| `gru_cell` | 256x512 | 917 µs | 542 µs | 0.59× | 625 µs | 317 µs | 0.51× | 6.0 MB | 512 KB | yes |
| `rnn_cell` | 256x512 | 458 µs | 320 µs | 0.70× | 238 µs | 128 µs | 0.54× | 2.0 MB | 512 KB | yes |
| `conv2d` | 16x64x56x56, 64 3x3 | 2.74 ms | 984 µs | 0.36× | 2.48 ms | 791 µs | 0.32× | 12.2 MB | 12.2 MB | yes |
| `conv2d_stride2` | 16x64x56x56, 128 3x3 /2 | 1.58 ms | 810 µs | 0.51× | 1.40 ms | 617 µs | 0.44× | 6.1 MB | 6.1 MB | yes |
| `conv2d_depthwise` | 16x64x56x56, 3x3 | 508 µs | 439 µs | 0.86× | 328 µs | 252 µs | 0.77× | 12.2 MB | 12.2 MB | yes |
| `conv1d` | 16x128x1024, 128 k3 | 1.39 ms | 638 µs | 0.46× | 1.18 ms | 424 µs | 0.36× | 8.0 MB | 8.0 MB | yes |
| `conv_transpose2d` | 16x64x28x28, 32 4x4 /2 | 1.59 ms | 1.18 ms | 0.74× | 1.38 ms | 986 µs | 0.72× | 6.1 MB | 6.1 MB | yes |
| `conv_transpose1d` | 16x128x512, 64 k4 /2 | 687 µs | 738 µs | **1.07×** | 485 µs | 541 µs | **1.12×** | 4.0 MB | 4.0 MB | yes |
| `max_pool2d` | 16x64x112x112, 2x2 | 758 µs | 652 µs | 0.86× | 503 µs | 570 µs | **1.13×** | 12.2 MB | 12.2 MB | yes |
| `max_pool2d_3x3` | 16x64x112x112, 3x3 /2 | 822 µs | 702 µs | 0.86× | 595 µs | 532 µs | 0.89× | 12.2 MB | 12.2 MB | yes |
| `max_pool2d_with_indices` | 16x64x112x112, 2x2 | 1.59 ms | 955 µs | 0.60× | 1.46 ms | 737 µs | 0.51× | 73.5 MB | 36.8 MB | yes |
| `avg_pool2d` | 16x64x112x112, 2x2 | 771 µs | 712 µs | 0.92× | 506 µs | 513 µs | **1.01×** | 12.2 MB | 12.2 MB | yes |
| `adaptive_avg_pool2d` | 16x64x56x56 to 7x7 | 283 µs | 256 µs | 0.90× | 120 µs | 118 µs | 0.99× | 196 KB | 196 KB | yes |
| `global_avg_pool2d` | 16x64x56x56 | 312 µs | 244 µs | 0.78× | 117 µs | 108 µs | 0.92× | 4 KB | 4 KB | yes |
| `global_max_pool2d` | 16x64x56x56 | 324 µs | 253 µs | 0.78× | 124 µs | 106 µs | 0.86× | 4 KB | 4 KB | yes |
| `upsample_nearest2d` | 16x64x56x56 to 112 | 1.71 ms | 764 µs | 0.45× | 1.03 ms | 601 µs | 0.58× | 49.0 MB | 49.0 MB | yes |
| `upsample_bilinear2d` | 16x64x56x56 to 112 | 1.49 ms | 775 µs | 0.52× | 1.27 ms | 598 µs | 0.47× | 49.0 MB | 49.0 MB | yes |
| `einsum` | bij,bjk->bik 32x256 | 770 µs | 495 µs | 0.64× | 592 µs | 338 µs | 0.57× | 8.0 MB | 8.0 MB | yes |
| `pairwise_squared_distances` | 4096x128, 4096x128 | 4.76 ms | 4.89 ms | **1.03×** | 4.75 ms | 4.79 ms | **1.01×** | 192.0 MB | 64.0 MB | yes |
| `sgd_momentum` | 4M | 1.06 ms | 980 µs | 0.93× | 841 µs | 841 µs | 1.00× | 32.0 MB | 32.0 MB | yes |
| `adam` | 4M | 2.58 ms | 2.52 ms | 0.98× | 2.44 ms | 2.46 ms | **1.01×** | 80.0 MB | 48.0 MB | yes |
| `adamw` | 4M | 2.84 ms | 2.77 ms | 0.98× | 2.70 ms | 2.73 ms | **1.01×** | 96.0 MB | 48.0 MB | yes |
| `clip_grad_norm` | 4 x 1M | 1.58 ms | 610 µs | 0.39× | 1.43 ms | 440 µs | 0.31× | 16.0 MB | 16.0 MB | yes |
| `uniform` | 2048x2048 | 385 µs | 281 µs | 0.73× | 175 µs | 153 µs | 0.88× | 16.0 MB | 16.0 MB | yes |
| `normal` | 2048x2048 | 499 µs | 297 µs | 0.60× | 288 µs | 156 µs | 0.54× | 16.0 MB | 16.0 MB | yes |
| `bernoulli` | 2048x2048 | 360 µs | 221 µs | 0.61× | 135 µs | 81.2 µs | 0.60× | 4.0 MB | 4.0 MB | yes |
| `randperm` | 1M | 6.17 ms | 1.35 ms | 0.22× | 5.88 ms | 1.27 ms | 0.22× | 48.1 MB | 8.0 MB | yes |
| `dropout` | 2048x2048 | 960 µs | 485 µs | 0.51× | 722 µs | 307 µs | 0.42× | 36.0 MB | 16.0 MB | yes |
| `xavier_uniform` | 4096x1024 | 365 µs | 294 µs | 0.81× | 162 µs | 163 µs | **1.01×** | 16.0 MB | 16.0 MB | yes |
| `kaiming_normal` | 4096x1024 | 498 µs | 324 µs | 0.65× | 286 µs | 174 µs | 0.61× | 16.0 MB | 16.0 MB | yes |

### Ours on `cpu` against torch `cpu`

| Case | Shape | Ours | PyTorch | Speed (torch time / ours) | Streamed: ours | Streamed: PyTorch | Streamed: speed | Same result |
|---|---|---|---|---|---|---|---|---|
| `abs` | 2048x2048 | 342 µs | 193 µs | 0.57× | 339 µs | 195 µs | 0.58× | yes |
| `neg` | 2048x2048 | 318 µs | 200 µs | 0.63× | 323 µs | 191 µs | 0.59× | yes |
| `square` | 2048x2048 | 342 µs | 185 µs | 0.54× | 334 µs | 194 µs | 0.58× | yes |
| `sign` | 2048x2048 | 320 µs | 219 µs | 0.68× | 338 µs | 188 µs | 0.56× | yes |
| `ceil` | 2048x2048 | 799 µs | 553 µs | 0.69× | 840 µs | 580 µs | 0.69× | yes |
| `floor` | 2048x2048 | 320 µs | 187 µs | 0.58× | 348 µs | 192 µs | 0.55× | yes |
| `round` | 2048x2048 | 325 µs | 206 µs | 0.63× | 330 µs | 202 µs | 0.61× | yes |
| `trunc` | 2048x2048 | 293 µs | 201 µs | 0.69× | 310 µs | 191 µs | 0.62× | yes |
| `exp` | 2048x2048 | 1.21 ms | 676 µs | 0.56× | 1.25 ms | 707 µs | 0.57× | yes |
| `expm1` | 2048x2048 | 2.18 ms | 2.03 ms | 0.93× | 2.20 ms | 2.09 ms | 0.95× | yes |
| `sin` | 2048x2048 | 1.42 ms | 544 µs | 0.38× | 1.42 ms | 579 µs | 0.41× | yes |
| `cos` | 2048x2048 | 1.62 ms | 598 µs | 0.37× | 1.65 ms | 630 µs | 0.38× | yes |
| `tan` | 2048x2048 | 1.89 ms | 1.74 ms | 0.92× | 1.84 ms | 1.80 ms | 0.98× | yes |
| `tanh` | 2048x2048 | 1.75 ms | 2.37 ms | **1.35×** | 1.79 ms | 2.42 ms | **1.35×** | yes |
| `sinh` | 2048x2048 | 1.27 ms | 1.23 ms | 0.96× | 1.35 ms | 1.23 ms | 0.91× | yes |
| `cosh` | 2048x2048 | 1.41 ms | 1.31 ms | 0.93× | 1.48 ms | 1.35 ms | 0.91× | yes |
| `asin` | 2048x2048 | 1.82 ms | 1.10 ms | 0.61× | 1.87 ms | 1.12 ms | 0.60× | yes |
| `acos` | 2048x2048 | 2.06 ms | 1.40 ms | 0.68× | 2.08 ms | 1.46 ms | 0.70× | yes |
| `atan` | 2048x2048 | 1.62 ms | 1.53 ms | 0.95× | 1.64 ms | 1.56 ms | 0.95× | yes |
| `asinh` | 2048x2048 | 1.87 ms | 1.78 ms | 0.95× | 1.90 ms | 1.84 ms | 0.97× | yes |
| `atanh` | 2048x2048 | 1.87 ms | 2.13 ms | **1.14×** | 1.83 ms | 2.19 ms | **1.20×** | yes |
| `erf` | 2048x2048 | 1.92 ms | 560 µs | 0.29× | 1.98 ms | 563 µs | 0.28× | yes |
| `sigmoid` | 2048x2048 | 1.45 ms | 774 µs | 0.53× | 1.51 ms | 805 µs | 0.53× | yes |
| `relu` | 2048x2048 | 320 µs | 194 µs | 0.61× | 317 µs | 194 µs | 0.61× | yes |
| `relu6` | 2048x2048 | 314 µs | 188 µs | 0.60× | 317 µs | 198 µs | 0.63× | yes |
| `leaky_relu` | 2048x2048 | 493 µs | 186 µs | 0.38× | 496 µs | 187 µs | 0.38× | yes |
| `elu` | 2048x2048 | 1.55 ms | 2.27 ms | **1.46×** | 1.56 ms | 2.36 ms | **1.51×** | yes |
| `selu` | 2048x2048 | 1.56 ms | 2.28 ms | **1.46×** | 1.54 ms | 2.31 ms | **1.50×** | yes |
| `celu` | 2048x2048 | 1.61 ms | 2.26 ms | **1.41×** | 1.64 ms | 2.32 ms | **1.41×** | yes |
| `gelu` | 2048x2048 | 2.49 ms | 432 µs | 0.17× | 2.44 ms | 434 µs | 0.18× | yes |
| `gelu_tanh` | 2048x2048 | 2.55 ms | 677 µs | 0.27× | 2.59 ms | 699 µs | 0.27× | yes |
| `silu` | 2048x2048 | 1.70 ms | 774 µs | 0.45× | 1.76 ms | 824 µs | 0.47× | yes |
| `mish` | 2048x2048 | 6.42 ms | 7.28 ms | **1.13×** | 6.77 ms | 7.43 ms | **1.10×** | yes |
| `softplus` | 2048x2048 | 3.50 ms | 2.75 ms | 0.78× | 3.55 ms | 2.80 ms | 0.79× | yes |
| `softsign` | 2048x2048 | 318 µs | 989 µs | **3.10×** | 342 µs | 990 µs | **2.90×** | yes |
| `hardsigmoid` | 2048x2048 | 346 µs | 182 µs | 0.53× | 381 µs | 185 µs | 0.49× | yes |
| `hardswish` | 2048x2048 | 354 µs | 192 µs | 0.54× | 362 µs | 192 µs | 0.53× | yes |
| `hardtanh` | 2048x2048 | 508 µs | 195 µs | 0.38× | 484 µs | 197 µs | 0.41× | yes |
| `hardshrink` | 2048x2048 | 319 µs | 192 µs | 0.60× | 327 µs | 191 µs | 0.58× | yes |
| `softshrink` | 2048x2048 | 336 µs | 314 µs | 0.93× | 345 µs | 262 µs | 0.76× | yes |
| `thresholded_relu` | 2048x2048 | 354 µs | 194 µs | 0.55× | 309 µs | 204 µs | 0.66× | yes |
| `squared_relu` | 2048x2048 | 315 µs | 576 µs | **1.83×** | 347 µs | 580 µs | **1.67×** | yes |
| `isnan` | 2048x2048 | 93.1 µs | 259 µs | **2.78×** | 108 µs | 263 µs | **2.44×** | yes |
| `isinf` | 2048x2048 | 118 µs | 467 µs | **3.97×** | 102 µs | 513 µs | **5.05×** | yes |
| `copy` | 2048x2048 | 321 µs | 211 µs | 0.66× | 335 µs | 189 µs | 0.57× | yes |
| `cast_i32` | 2048x2048 | 806 µs | 561 µs | 0.70× | 837 µs | 587 µs | 0.70× | yes |
| `clamp` | 2048x2048 | 506 µs | 194 µs | 0.38× | 518 µs | 241 µs | 0.46× | yes |
| `log` | 2048x2048 | 1.46 ms | 1.26 ms | 0.87× | 1.48 ms | 1.29 ms | 0.87× | yes |
| `log2` | 2048x2048 | 1.52 ms | 1.34 ms | 0.88× | 1.53 ms | 1.40 ms | 0.91× | yes |
| `log10` | 2048x2048 | 1.58 ms | 1.34 ms | 0.85× | 1.60 ms | 1.39 ms | 0.87× | yes |
| `log1p` | 2048x2048 | 1.74 ms | 1.23 ms | 0.71× | 1.76 ms | 1.28 ms | 0.73× | yes |
| `sqrt` | 2048x2048 | 289 µs | 187 µs | 0.65× | 309 µs | 195 µs | 0.63× | yes |
| `rsqrt` | 2048x2048 | 372 µs | 246 µs | 0.66× | 352 µs | 206 µs | 0.58× | yes |
| `reciprocal` | 2048x2048 | 318 µs | 191 µs | 0.60× | 336 µs | 194 µs | 0.58× | yes |
| `acosh` | 2048x2048 | 1.70 ms | 1.58 ms | 0.93× | 1.72 ms | 1.67 ms | 0.97× | yes |
| `add` | 2048x2048 | 487 µs | 412 µs | 0.85× | 509 µs | 414 µs | 0.81× | yes |
| `sub` | 2048x2048 | 525 µs | 406 µs | 0.77× | 550 µs | 407 µs | 0.74× | yes |
| `mul` | 2048x2048 | 529 µs | 414 µs | 0.78× | 533 µs | 415 µs | 0.78× | yes |
| `div` | 2048x2048 | 585 µs | 413 µs | 0.71× | 560 µs | 408 µs | 0.73× | yes |
| `maximum` | 2048x2048 | 558 µs | 413 µs | 0.74× | 559 µs | 412 µs | 0.74× | yes |
| `minimum` | 2048x2048 | 553 µs | 401 µs | 0.73× | 621 µs | 405 µs | 0.65× | yes |
| `pow` | 2048x2048 | 3.03 ms | 5.63 ms | **1.86×** | 2.99 ms | 5.63 ms | **1.88×** | yes |
| `atan2` | 2048x2048 | 1.85 ms | 2.34 ms | **1.26×** | 1.89 ms | 2.40 ms | **1.27×** | yes |
| `fmod` | 2048x2048 | 3.27 ms | 1.30 ms | 0.40× | 3.36 ms | 1.34 ms | 0.40× | yes |
| `remainder` | 2048x2048 | 3.37 ms | 1.46 ms | 0.44× | 3.42 ms | 1.51 ms | 0.44× | yes |
| `floor_div` | 2048x2048 | 1.03 ms | 2.05 ms | **2.00×** | 1.03 ms | 2.14 ms | **2.08×** | yes |
| `eq` | 2048x2048 | 2.47 ms | 1.76 ms | 0.71× | 2.55 ms | 1.80 ms | 0.71× | yes |
| `ne` | 2048x2048 | 297 µs | 290 µs | 0.98× | 293 µs | 328 µs | **1.12×** | yes |
| `lt` | 2048x2048 | 312 µs | 276 µs | 0.89× | 300 µs | 286 µs | 0.95× | yes |
| `le` | 2048x2048 | 290 µs | 327 µs | **1.13×** | 309 µs | 298 µs | 0.97× | yes |
| `gt` | 2048x2048 | 313 µs | 277 µs | 0.88× | 322 µs | 283 µs | 0.88× | yes |
| `ge` | 2048x2048 | 321 µs | 315 µs | 0.98× | 311 µs | 299 µs | 0.96× | yes |
| `logical_and` | 2048x2048 | 72.7 µs | 53.0 µs | 0.73× | 74.2 µs | 52.8 µs | 0.71× | yes |
| `logical_or` | 2048x2048 | 72.7 µs | 53.1 µs | 0.73× | 73.1 µs | 52.3 µs | 0.71× | yes |
| `logical_xor` | 2048x2048 | 88.0 µs | 54.0 µs | 0.61× | 87.3 µs | 52.6 µs | 0.60× | yes |
| `logical_not` | 2048x2048 | 74.8 µs | 51.2 µs | 0.68× | 77.2 µs | 51.7 µs | 0.67× | yes |
| `where` | 2048x2048 | 551 µs | 455 µs | 0.83× | 573 µs | 434 µs | 0.76× | yes |
| `axpy` | 2048x2048 | 526 µs | 426 µs | 0.81× | 548 µs | 434 µs | 0.79× | yes |
| `bias_add` | 2048x2048 | 498 µs | 211 µs | 0.42× | 511 µs | 189 µs | 0.37× | yes |
| `add_n` | 3 x 2048x2048 | 1.10 ms | 885 µs | 0.80× | 1.15 ms | 907 µs | 0.79× | yes |
| `prelu` | 2048x2048 | 547 µs | 220 µs | 0.40× | 477 µs | 192 µs | 0.40× | yes |
| `bitwise_and` | 2048x2048 i32 | 565 µs | 415 µs | 0.74× | 553 µs | 435 µs | 0.79× | yes |
| `bitwise_or` | 2048x2048 i32 | 517 µs | 422 µs | 0.82× | 483 µs | 416 µs | 0.86× | yes |
| `bitwise_xor` | 2048x2048 i32 | 553 µs | 424 µs | 0.77× | 540 µs | 409 µs | 0.76× | yes |
| `bitwise_not` | 2048x2048 i32 | 309 µs | 188 µs | 0.61× | 335 µs | 191 µs | 0.57× | yes |
| `shift_left` | 2048x2048 i32 | 514 µs | 408 µs | 0.79× | 561 µs | 413 µs | 0.74× | yes |
| `shift_right` | 2048x2048 i32 | 548 µs | 408 µs | 0.74× | 555 µs | 414 µs | 0.75× | yes |
| `sum` | 2048x2048 | 164 µs | 57.9 µs | 0.35× | 165 µs | 57.6 µs | 0.35× | yes |
| `sum_columns` | 2048x2048 | 3.23 ms | 111 µs | 0.03× | 3.20 ms | 111 µs | 0.03× | yes |
| `sum_all` | 2048x2048 | 105 µs | 61.5 µs | 0.59× | 102 µs | 61.1 µs | 0.60× | yes |
| `mean` | 2048x2048 | 168 µs | 59.3 µs | 0.35× | 165 µs | 58.6 µs | 0.35× | yes |
| `prod` | 2048x2048 | 2.22 ms | 69.7 µs | 0.03× | 2.24 ms | 66.2 µs | 0.03× | yes |
| `max` | 2048x2048 | 3.53 ms | 98.3 µs | 0.03× | 3.57 ms | 59.1 µs | 0.02× | yes |
| `min` | 2048x2048 | 3.54 ms | 60.6 µs | 0.02× | 3.58 ms | 66.8 µs | 0.02× | yes |
| `sum_of_squares` | 2048x2048 | 241 µs | 62.7 µs | 0.26× | 238 µs | 75.9 µs | 0.32× | yes |
| `var` | 2048x2048 | 943 µs | 3.80 ms | **4.03×** | 939 µs | 3.85 ms | **4.10×** | yes |
| `std` | 2048x2048 | 912 µs | 3.81 ms | **4.18×** | 936 µs | 3.84 ms | **4.11×** | yes |
| `norm` | 2048x2048 | 241 µs | 62.8 µs | 0.26× | 240 µs | 63.4 µs | 0.26× | yes |
| `norm_1` | 2048x2048 | 412 µs | 122 µs | 0.30× | 417 µs | 121 µs | 0.29× | yes |
| `logsumexp` | 2048x2048 | 5.39 ms | 1.50 ms | 0.28× | 5.41 ms | 1.40 ms | 0.26× | yes |
| `normalize` | 2048x2048 | 754 µs | 284 µs | 0.38× | 768 µs | 296 µs | 0.39× | yes |
| `argmax` | 2048x2048 | 1.21 ms | 521 µs | 0.43× | 1.22 ms | 540 µs | 0.44× | yes |
| `argmin` | 2048x2048 | 1.20 ms | 521 µs | 0.43× | 1.21 ms | 531 µs | 0.44× | yes |
| `cumsum` | 2048x2048 | 710 µs | 648 µs | 0.91× | 655 µs | 666 µs | **1.02×** | yes |
| `cumprod` | 2048x2048 | 891 µs | 940 µs | **1.06×** | 847 µs | 1.02 ms | **1.20×** | yes |
| `any` | 2048x2048 | 39.7 µs | 162 µs | **4.09×** | 40.1 µs | 184 µs | **4.60×** | yes |
| `all` | 2048x2048 | 39.7 µs | 46.1 µs | **1.16×** | 40.0 µs | 46.1 µs | **1.15×** | yes |
| `softmax` | 2048x2048 | 5.86 ms | 1.03 ms | 0.18× | 5.94 ms | 1.08 ms | 0.18× | yes |
| `log_softmax` | 2048x2048 | 5.94 ms | 965 µs | 0.16× | 5.92 ms | 965 µs | 0.16× | yes |
| `softmax_columns` | 2048x2048 | 13.1 ms | 5.04 ms | 0.39× | 12.9 ms | 4.74 ms | 0.37× | yes |
| `sum_to_shape` | 2048x2048 | 2.70 ms | 118 µs | 0.04× | 3.05 ms | 113 µs | 0.04× | yes |
| `asum` | 16777216 | 669 µs | 566 µs | 0.84× | 722 µs | 555 µs | 0.77× | yes |
| `nrm2` | 16777216 | 521 µs | 506 µs | 0.97× | 558 µs | 547 µs | 0.98× | yes |
| `scal` | 16777216 | 1.57 ms | 1.10 ms | 0.70× | 1.64 ms | 1.13 ms | 0.69× | yes |
| `matvec` | 4096x4096 | 622 µs | 622 µs | **1.00×** | 655 µs | 649 µs | 0.99× | yes |
| `gemv_trans` | 4096x4096 | 845 µs | 795 µs | 0.94× | 912 µs | 821 µs | 0.90× | yes |
| `ger` | 4096x4096 | 2.61 ms | 1.08 ms | 0.41× | 2.64 ms | 1.11 ms | 0.42× | yes |
| `gemm_strided_batched` | 64 x 256x256x256 | 3.21 ms | 2.51 ms | 0.78× | 3.24 ms | 2.52 ms | 0.78× | yes |
| `transpose` | 2048x2048 | 1.41 ms | 733 µs | 0.52× | 1.49 ms | 787 µs | 0.53× | yes |
| `permute` | 32x64x32x64 | 579 µs | 290 µs | 0.50× | 609 µs | 266 µs | 0.44× | yes |
| `concat` | 2 x 2048x2048 | 1.03 ms | 788 µs | 0.76× | 1.09 ms | 821 µs | 0.75× | yes |
| `stack` | 2 x 2048x2048 | 756 µs | 546 µs | 0.72× | 770 µs | 555 µs | 0.72× | yes |
| `flip` | 2048x2048 | 394 µs | 399 µs | **1.01×** | 405 µs | 408 µs | **1.01×** | yes |
| `roll` | 2048x2048 | 461 µs | 298 µs | 0.65× | 479 µs | 311 µs | 0.65× | yes |
| `pad` | 2048x2048 | 598 µs | 377 µs | 0.63× | 572 µs | 347 µs | 0.61× | yes |
| `pad_reflect` | 2048x2048 | 910 µs | 192 µs | 0.21× | 923 µs | 196 µs | 0.21× | yes |
| `repeat` | 1024x1024 x (2, 2) | 411 µs | 286 µs | 0.70× | 378 µs | 289 µs | 0.76× | yes |
| `tril` | 2048x2048 | 1.16 ms | 331 µs | 0.29× | 1.21 ms | 333 µs | 0.28× | yes |
| `triu` | 2048x2048 | 1.07 ms | 330 µs | 0.31× | 1.12 ms | 333 µs | 0.30× | yes |
| `gather` | 2048x2048 | 11.2 ms | 578 µs | 0.05× | 11.2 ms | 618 µs | 0.06× | yes |
| `index_select` | 2048x2048, 1024 rows | 154 µs | 88.2 µs | 0.57× | 148 µs | 87.1 µs | 0.59× | yes |
| `diagonal` | 2048x2048 | 1.7 µs | 2.2 µs | **1.32×** | 1.7 µs | 1.9 µs | **1.12×** | yes |
| `depth_to_space` | 8x256x64x64, block 2 | 4.61 ms | 2.04 ms | 0.44× | 4.52 ms | 2.10 ms | 0.46× | yes |
| `space_to_depth` | 8x64x128x128, block 2 | 1.11 ms | 2.21 ms | **2.00×** | 1.15 ms | 2.31 ms | **2.01×** | yes |
| `embedding` | 50000x256, 16384 ids | 618 µs | 476 µs | 0.77× | 645 µs | 435 µs | 0.67× | yes |
| `one_hot` | 65536 ids, 1000 classes | 9.07 ms | 4.68 ms | 0.52× | 11.6 ms | 4.77 ms | 0.41× | yes |
| `scatter` | 2048x2048 | 19.4 ms | 996 µs | 0.05× | 19.4 ms | 1.05 ms | 0.05× | yes |
| `scatter_reduce_sum` | 2048x2048 | 21.8 ms | 1.21 ms | 0.06× | 21.8 ms | 1.31 ms | 0.06× | yes |
| `index_put_accumulate` | 4M + 1M values | 6.54 ms | 2.43 ms | 0.37× | 6.60 ms | 2.50 ms | 0.38× | yes |
| `masked_select` | 2048x2048 | 13.7 ms | 3.17 ms | 0.23× | 13.7 ms | 3.60 ms | 0.26× | yes |
| `masked_scatter` | 2048x2048 | 14.2 ms | 4.45 ms | 0.31× | 14.1 ms | 4.10 ms | 0.29× | yes |
| `nonzero` | 2048x2048 | 20.2 ms | 1.98 ms | 0.10× | 20.5 ms | 1.82 ms | 0.09× | yes |
| `unique` | 1M in [0, 4096) | 100.3 ms | 30.5 ms | 0.30× | 100.1 ms | 30.0 ms | 0.30× | yes |
| `arange` | 16777216 | 8.05 ms | 897 µs | 0.11× | 8.10 ms | 921 µs | 0.11× | yes |
| `full_like` | 2048x2048 | 335 µs | 147 µs | 0.44× | 278 µs | 148 µs | 0.53× | yes |
| `slice_scatter` | 2048x2048 | 715 µs | 591 µs | 0.83× | 717 µs | 606 µs | 0.85× | yes |
| `select_scatter` | 2048x2048 | 355 µs | 188 µs | 0.53× | 314 µs | 207 µs | 0.66× | yes |
| `diagonal_scatter` | 2048x2048 | 327 µs | 199 µs | 0.61× | 356 µs | 208 µs | 0.58× | yes |
| `sort` | 2048x2048 | 20.8 ms | 28.1 ms | **1.35×** | 21.0 ms | 27.9 ms | **1.33×** | yes |
| `sort_flat` | 1M | 29.8 ms | 60.1 ms | **2.02×** | 29.8 ms | 60.2 ms | **2.02×** | yes |
| `argsort` | 2048x2048 | 22.1 ms | 27.3 ms | **1.23×** | 21.9 ms | 28.5 ms | **1.30×** | yes |
| `searchsorted` | 65536 sorted, 1M values | 7.70 ms | 7.56 ms | 0.98× | 7.75 ms | 7.62 ms | 0.98× | yes |
| `bucketize` | 1M values, 1024 boundaries | 2.31 ms | 1.87 ms | 0.81× | 2.23 ms | 2.01 ms | 0.90× | yes |
| `unsorted_segment_sum` | 4M into 1024 | 26.9 ms | 2.70 ms | 0.10× | 26.9 ms | 2.72 ms | 0.10× | yes |
| `unsorted_segment_max` | 4M into 1024 | 25.8 ms | 15.5 ms | 0.60× | 25.8 ms | 15.4 ms | 0.60× | yes |
| `segment_sum` | 4M into 1024 sorted | 26.9 ms | 13.4 ms | 0.50× | 26.6 ms | 13.5 ms | 0.51× | yes |
| `layer_norm` | 8192x1024 | 5.56 ms | 964 µs | 0.17× | 5.69 ms | 1.07 ms | 0.19× | yes |
| `rms_norm` | 8192x1024 | 3.20 ms | 2.61 ms | 0.82× | 3.25 ms | 2.63 ms | 0.81× | yes |
| `group_norm` | 32x64x32x32, 8 groups | 1.50 ms | 195 µs | 0.13× | 1.51 ms | 130 µs | 0.09× | yes |
| `instance_norm` | 32x64x32x32 | 900 µs | 736 µs | 0.82× | 910 µs | 737 µs | 0.81× | yes |
| `batch_norm` | 32x64x32x32, training | 15.4 ms | 773 µs | 0.05× | 15.3 ms | 777 µs | 0.05× | yes |
| `mse_loss` | 2048x2048 | 1.12 ms | 701 µs | 0.63× | 1.35 ms | 773 µs | 0.57× | yes |
| `huber_loss` | 2048x2048 | 1.14 ms | 650 µs | 0.57× | 1.19 ms | 737 µs | 0.62× | yes |
| `smooth_l1_loss` | 2048x2048 | 1.18 ms | 639 µs | 0.54× | 1.24 ms | 741 µs | 0.60× | yes |
| `bce_with_logits` | 2048x2048 | 4.72 ms | 4.19 ms | 0.89× | 4.81 ms | 4.22 ms | 0.88× | yes |
| `kl_div` | 8192x1000 | 3.55 ms | 6.09 ms | **1.72×** | 3.43 ms | 7.03 ms | **2.05×** | yes |
| `cross_entropy` | 8192x1000 | 7.61 ms | 2.73 ms | 0.36× | 7.66 ms | 2.57 ms | 0.34× | yes |
| `nll_loss` | 8192x1000 | 54.2 µs | 7.7 µs | 0.14× | 53.8 µs | 7.3 µs | 0.14× | yes |
| `accuracy` | 8192x1000 | 1.10 ms | 1.55 ms | **1.42×** | 1.11 ms | 1.37 ms | **1.23×** | yes |
| `attention` | 8x8x1024x64 | 114.2 ms | 17.6 ms | 0.15× | 114.0 ms | 17.5 ms | 0.15× | yes |
| `attention_causal` | 8x8x1024x64 | 121.0 ms | 15.9 ms | 0.13× | 121.5 ms | 16.1 ms | 0.13× | yes |
| `lstm_cell` | 256x512 | 3.24 ms | 1.76 ms | 0.54× | 3.30 ms | 1.68 ms | 0.51× | yes |
| `gru_cell` | 256x512 | 1.06 ms | 1.11 ms | **1.05×** | 1.10 ms | 1.17 ms | **1.06×** | yes |
| `rnn_cell` | 256x512 | 321 µs | 347 µs | **1.08×** | 331 µs | 414 µs | **1.25×** | yes |
| `conv2d` | 16x64x56x56, 64 3x3 | 19.6 ms | 8.57 ms | 0.44× | 19.4 ms | 8.37 ms | 0.43× | yes |
| `conv2d_stride2` | 16x64x56x56, 128 3x3 /2 | 6.06 ms | 5.33 ms | 0.88× | 6.03 ms | 5.21 ms | 0.86× | yes |
| `conv2d_depthwise` | 16x64x56x56, 3x3 | 22.9 ms | 2.03 ms | 0.09× | 22.8 ms | 1.75 ms | 0.08× | yes |
| `conv1d` | 16x128x1024, 128 k3 | 6.02 ms | 1.81 ms | 0.30× | 6.00 ms | 1.81 ms | 0.30× | yes |
| `conv_transpose2d` | 16x64x28x28, 32 4x4 /2 | 24.7 ms | 1.99 ms | 0.08× | 24.7 ms | 1.95 ms | 0.08× | yes |
| `conv_transpose1d` | 16x128x512, 64 k4 /2 | 6.08 ms | 845 µs | 0.14× | 6.58 ms | 859 µs | 0.13× | yes |
| `max_pool2d` | 16x64x112x112, 2x2 | 51.1 ms | 4.36 ms | 0.09× | 51.1 ms | 4.37 ms | 0.09× | yes |
| `max_pool2d_3x3` | 16x64x112x112, 3x3 /2 | 109.4 ms | 9.03 ms | 0.08× | 108.7 ms | 9.02 ms | 0.08× | yes |
| `max_pool2d_with_indices` | 16x64x112x112, 2x2 | 39.8 ms | 4.34 ms | 0.11× | 41.7 ms | 4.39 ms | 0.11× | yes |
| `avg_pool2d` | 16x64x112x112, 2x2 | 50.2 ms | 2.71 ms | 0.05× | 50.7 ms | 2.72 ms | 0.05× | yes |
| `adaptive_avg_pool2d` | 16x64x56x56 to 7x7 | 796 µs | 215 µs | 0.27× | 809 µs | 213 µs | 0.26× | yes |
| `global_avg_pool2d` | 16x64x56x56 | 234 µs | 47.8 µs | 0.20× | 233 µs | 48.4 µs | 0.21× | yes |
| `global_max_pool2d` | 16x64x56x56 | 5.29 ms | 47.4 µs | 0.01× | 5.30 ms | 46.7 µs | 0.01× | yes |
| `upsample_nearest2d` | 16x64x56x56 to 112 | 11.4 ms | 1.17 ms | 0.10× | 11.4 ms | 1.16 ms | 0.10× | yes |
| `upsample_bilinear2d` | 16x64x56x56 to 112 | 15.5 ms | 3.99 ms | 0.26× | 15.5 ms | 3.90 ms | 0.25× | yes |
| `einsum` | bij,bjk->bik 32x256 | 1.53 ms | 1.06 ms | 0.69× | 1.58 ms | 1.08 ms | 0.68× | yes |
| `pairwise_squared_distances` | 4096x128, 4096x128 | 12.7 ms | 8.00 ms | 0.63× | 12.7 ms | 8.07 ms | 0.64× | yes |
| `sgd_momentum` | 4M | 1.17 ms | 878 µs | 0.75× | 1.17 ms | 878 µs | 0.75× | yes |
| `adam` | 4M | 3.39 ms | 2.60 ms | 0.76× | 3.46 ms | 2.62 ms | 0.76× | yes |
| `adamw` | 4M | 3.83 ms | 2.92 ms | 0.76× | 3.89 ms | 2.88 ms | 0.74× | yes |
| `clip_grad_norm` | 4 x 1M | 559 µs | 389 µs | 0.70× | 575 µs | 396 µs | 0.69× | yes |
| `uniform` | 2048x2048 | 2.49 ms | 8.86 ms | **3.57×** | 2.49 ms | 8.87 ms | **3.56×** | yes |
| `normal` | 2048x2048 | 10.0 ms | 33.7 ms | **3.37×** | 10.2 ms | 33.6 ms | **3.31×** | yes |
| `bernoulli` | 2048x2048 | 2.12 ms | 10.6 ms | **4.98×** | 2.17 ms | 10.6 ms | **4.90×** | yes |
| `randperm` | 1M | 121.4 ms | 3.08 ms | 0.03× | 121.4 ms | 3.27 ms | 0.03× | yes |
| `dropout` | 2048x2048 | 3.01 ms | 11.4 ms | **3.79×** | 3.02 ms | 11.1 ms | **3.68×** | yes |
| `xavier_uniform` | 4096x1024 | 2.46 ms | 8.85 ms | **3.60×** | 2.45 ms | 8.87 ms | **3.62×** | yes |
| `kaiming_normal` | 4096x1024 | 10.1 ms | 33.9 ms | **3.35×** | 10.1 ms | 34.1 ms | **3.37×** | yes |

## The best of each side

Per case, the fastest of our devices against the fastest PyTorch device. This is what a program gets when
it moves its data where the tuning file says (`matmul_device()` and friends).

| Case | Shape | Ours: best | PyTorch: best | Speed |
|---|---|---|---|---|
| `abs` | 2048x2048 | 342 µs on `cpu` | 193 µs on `cpu` | 0.57× |
| `neg` | 2048x2048 | 318 µs on `cpu` | 200 µs on `cpu` | 0.63× |
| `square` | 2048x2048 | 342 µs on `cpu` | 185 µs on `cpu` | 0.54× |
| `sign` | 2048x2048 | 320 µs on `cpu` | 219 µs on `cpu` | 0.68× |
| `ceil` | 2048x2048 | 666 µs on `metal:0` | 553 µs on `cpu` | 0.83× |
| `floor` | 2048x2048 | 320 µs on `cpu` | 187 µs on `cpu` | 0.58× |
| `round` | 2048x2048 | 325 µs on `cpu` | 206 µs on `cpu` | 0.63× |
| `trunc` | 2048x2048 | 293 µs on `cpu` | 201 µs on `cpu` | 0.69× |
| `exp` | 2048x2048 | 404 µs on `metal:0` | 416 µs on `mps` | **1.03×** |
| `expm1` | 2048x2048 | 438 µs on `metal:0` | 426 µs on `mps` | 0.97× |
| `sin` | 2048x2048 | 407 µs on `metal:0` | 410 µs on `mps` | **1.01×** |
| `cos` | 2048x2048 | 424 µs on `metal:0` | 414 µs on `mps` | 0.98× |
| `tan` | 2048x2048 | 435 µs on `metal:0` | 410 µs on `mps` | 0.94× |
| `tanh` | 2048x2048 | 406 µs on `metal:0` | 418 µs on `mps` | **1.03×** |
| `sinh` | 2048x2048 | 426 µs on `metal:0` | 411 µs on `mps` | 0.96× |
| `cosh` | 2048x2048 | 418 µs on `metal:0` | 413 µs on `mps` | 0.99× |
| `asin` | 2048x2048 | 429 µs on `metal:0` | 421 µs on `mps` | 0.98× |
| `acos` | 2048x2048 | 407 µs on `metal:0` | 412 µs on `mps` | **1.01×** |
| `atan` | 2048x2048 | 410 µs on `metal:0` | 422 µs on `mps` | **1.03×** |
| `asinh` | 2048x2048 | 433 µs on `metal:0` | 425 µs on `mps` | 0.98× |
| `atanh` | 2048x2048 | 405 µs on `metal:0` | 408 µs on `mps` | **1.01×** |
| `erf` | 2048x2048 | 405 µs on `metal:0` | 406 µs on `mps` | **1.00×** |
| `sigmoid` | 2048x2048 | 437 µs on `metal:0` | 399 µs on `mps` | 0.91× |
| `relu` | 2048x2048 | 320 µs on `cpu` | 194 µs on `cpu` | 0.61× |
| `relu6` | 2048x2048 | 314 µs on `cpu` | 188 µs on `cpu` | 0.60× |
| `leaky_relu` | 2048x2048 | 424 µs on `metal:0` | 186 µs on `cpu` | 0.44× |
| `elu` | 2048x2048 | 427 µs on `metal:0` | 425 µs on `mps` | 1.00× |
| `selu` | 2048x2048 | 412 µs on `metal:0` | 409 µs on `mps` | 0.99× |
| `celu` | 2048x2048 | 426 µs on `metal:0` | 414 µs on `mps` | 0.97× |
| `gelu` | 2048x2048 | 412 µs on `metal:0` | 410 µs on `mps` | 0.99× |
| `gelu_tanh` | 2048x2048 | 430 µs on `metal:0` | 419 µs on `mps` | 0.97× |
| `silu` | 2048x2048 | 420 µs on `metal:0` | 424 µs on `mps` | **1.01×** |
| `mish` | 2048x2048 | 404 µs on `metal:0` | 406 µs on `mps` | **1.00×** |
| `softplus` | 2048x2048 | 428 µs on `metal:0` | 417 µs on `mps` | 0.98× |
| `softsign` | 2048x2048 | 318 µs on `cpu` | 989 µs on `cpu` | **3.10×** |
| `hardsigmoid` | 2048x2048 | 346 µs on `cpu` | 182 µs on `cpu` | 0.53× |
| `hardswish` | 2048x2048 | 354 µs on `cpu` | 192 µs on `cpu` | 0.54× |
| `hardtanh` | 2048x2048 | 408 µs on `metal:0` | 195 µs on `cpu` | 0.48× |
| `hardshrink` | 2048x2048 | 319 µs on `cpu` | 192 µs on `cpu` | 0.60× |
| `softshrink` | 2048x2048 | 336 µs on `cpu` | 314 µs on `cpu` | 0.93× |
| `thresholded_relu` | 2048x2048 | 354 µs on `cpu` | 194 µs on `cpu` | 0.55× |
| `squared_relu` | 2048x2048 | 315 µs on `cpu` | 576 µs on `cpu` | **1.83×** |
| `isnan` | 2048x2048 | 93.1 µs on `cpu` | 259 µs on `cpu` | **2.78×** |
| `isinf` | 2048x2048 | 118 µs on `cpu` | 467 µs on `cpu` | **3.97×** |
| `copy` | 2048x2048 | 321 µs on `cpu` | 211 µs on `cpu` | 0.66× |
| `cast_i32` | 2048x2048 | 709 µs on `metal:0` | 561 µs on `cpu` | 0.79× |
| `clamp` | 2048x2048 | 411 µs on `metal:0` | 194 µs on `cpu` | 0.47× |
| `log` | 2048x2048 | 418 µs on `metal:0` | 423 µs on `mps` | **1.01×** |
| `log2` | 2048x2048 | 403 µs on `metal:0` | 434 µs on `mps` | **1.08×** |
| `log10` | 2048x2048 | 429 µs on `metal:0` | 410 µs on `mps` | 0.96× |
| `log1p` | 2048x2048 | 422 µs on `metal:0` | 426 µs on `mps` | **1.01×** |
| `sqrt` | 2048x2048 | 289 µs on `cpu` | 187 µs on `cpu` | 0.65× |
| `rsqrt` | 2048x2048 | 372 µs on `cpu` | 246 µs on `cpu` | 0.66× |
| `reciprocal` | 2048x2048 | 318 µs on `cpu` | 191 µs on `cpu` | 0.60× |
| `acosh` | 2048x2048 | 430 µs on `metal:0` | 413 µs on `mps` | 0.96× |
| `add` | 2048x2048 | 487 µs on `cpu` | 412 µs on `cpu` | 0.85× |
| `sub` | 2048x2048 | 525 µs on `cpu` | 406 µs on `cpu` | 0.77× |
| `mul` | 2048x2048 | 529 µs on `cpu` | 414 µs on `cpu` | 0.78× |
| `div` | 2048x2048 | 543 µs on `metal:0` | 413 µs on `cpu` | 0.76× |
| `maximum` | 2048x2048 | 544 µs on `metal:0` | 413 µs on `cpu` | 0.76× |
| `minimum` | 2048x2048 | 553 µs on `cpu` | 401 µs on `cpu` | 0.73× |
| `pow` | 2048x2048 | 547 µs on `metal:0` | 584 µs on `mps` | **1.07×** |
| `atan2` | 2048x2048 | 543 µs on `metal:0` | 547 µs on `mps` | **1.01×** |
| `fmod` | 2048x2048 | 889 µs on `metal:0` | 814 µs on `mps` | 0.92× |
| `remainder` | 2048x2048 | 854 µs on `metal:0` | 825 µs on `mps` | 0.97× |
| `floor_div` | 2048x2048 | 863 µs on `metal:0` | 901 µs on `mps` | **1.04×** |
| `eq` | 2048x2048 | 1.80 ms on `metal:0` | 1.75 ms on `mps` | 0.97× |
| `ne` | 2048x2048 | 297 µs on `cpu` | 290 µs on `cpu` | 0.98× |
| `lt` | 2048x2048 | 312 µs on `cpu` | 276 µs on `cpu` | 0.89× |
| `le` | 2048x2048 | 290 µs on `cpu` | 327 µs on `cpu` | **1.13×** |
| `gt` | 2048x2048 | 313 µs on `cpu` | 277 µs on `cpu` | 0.88× |
| `ge` | 2048x2048 | 321 µs on `cpu` | 315 µs on `cpu` | 0.98× |
| `logical_and` | 2048x2048 | 72.7 µs on `cpu` | 53.0 µs on `cpu` | 0.73× |
| `logical_or` | 2048x2048 | 72.7 µs on `cpu` | 53.1 µs on `cpu` | 0.73× |
| `logical_xor` | 2048x2048 | 88.0 µs on `cpu` | 54.0 µs on `cpu` | 0.61× |
| `logical_not` | 2048x2048 | 74.8 µs on `cpu` | 51.2 µs on `cpu` | 0.68× |
| `where` | 2048x2048 | 551 µs on `cpu` | 455 µs on `cpu` | 0.83× |
| `axpy` | 2048x2048 | 526 µs on `cpu` | 426 µs on `cpu` | 0.81× |
| `bias_add` | 2048x2048 | 414 µs on `metal:0` | 211 µs on `cpu` | 0.51× |
| `add_n` | 3 x 2048x2048 | 967 µs on `metal:0` | 885 µs on `cpu` | 0.92× |
| `prelu` | 2048x2048 | 426 µs on `metal:0` | 220 µs on `cpu` | 0.52× |
| `bitwise_and` | 2048x2048 i32 | 555 µs on `metal:0` | 415 µs on `cpu` | 0.75× |
| `bitwise_or` | 2048x2048 i32 | 517 µs on `cpu` | 422 µs on `cpu` | 0.82× |
| `bitwise_xor` | 2048x2048 i32 | 553 µs on `cpu` | 424 µs on `cpu` | 0.77× |
| `bitwise_not` | 2048x2048 i32 | 309 µs on `cpu` | 188 µs on `cpu` | 0.61× |
| `shift_left` | 2048x2048 i32 | 514 µs on `cpu` | 408 µs on `cpu` | 0.79× |
| `shift_right` | 2048x2048 i32 | 548 µs on `metal:0` | 408 µs on `cpu` | 0.75× |
| `sum` | 2048x2048 | 164 µs on `cpu` | 57.9 µs on `cpu` | 0.35× |
| `sum_columns` | 2048x2048 | 383 µs on `metal:0` | 111 µs on `cpu` | 0.29× |
| `sum_all` | 2048x2048 | 105 µs on `cpu` | 61.5 µs on `cpu` | 0.59× |
| `mean` | 2048x2048 | 168 µs on `cpu` | 59.3 µs on `cpu` | 0.35× |
| `prod` | 2048x2048 | 295 µs on `metal:0` | 69.7 µs on `cpu` | 0.24× |
| `max` | 2048x2048 | 266 µs on `metal:0` | 98.3 µs on `cpu` | 0.37× |
| `min` | 2048x2048 | 318 µs on `metal:0` | 60.6 µs on `cpu` | 0.19× |
| `sum_of_squares` | 2048x2048 | 241 µs on `cpu` | 62.7 µs on `cpu` | 0.26× |
| `var` | 2048x2048 | 258 µs on `metal:0` | 275 µs on `mps` | **1.06×** |
| `std` | 2048x2048 | 298 µs on `metal:0` | 267 µs on `mps` | 0.90× |
| `norm` | 2048x2048 | 241 µs on `cpu` | 62.8 µs on `cpu` | 0.26× |
| `norm_1` | 2048x2048 | 308 µs on `metal:0` | 122 µs on `cpu` | 0.40× |
| `logsumexp` | 2048x2048 | 1.03 ms on `metal:0` | 932 µs on `mps` | 0.91× |
| `normalize` | 2048x2048 | 617 µs on `metal:0` | 284 µs on `cpu` | 0.46× |
| `argmax` | 2048x2048 | 271 µs on `metal:0` | 270 µs on `mps` | 1.00× |
| `argmin` | 2048x2048 | 276 µs on `metal:0` | 290 µs on `mps` | **1.05×** |
| `cumsum` | 2048x2048 | 544 µs on `vulkan:0` | 433 µs on `mps` | 0.80× |
| `cumprod` | 2048x2048 | 544 µs on `vulkan:0` | 410 µs on `mps` | 0.75× |
| `any` | 2048x2048 | 39.7 µs on `cpu` | 118 µs on `mps` | **2.99×** |
| `all` | 2048x2048 | 39.7 µs on `cpu` | 46.1 µs on `cpu` | **1.16×** |
| `softmax` | 2048x2048 | 463 µs on `metal:0` | 621 µs on `mps` | **1.34×** |
| `log_softmax` | 2048x2048 | 458 µs on `metal:0` | 658 µs on `mps` | **1.44×** |
| `softmax_columns` | 2048x2048 | 1.48 ms on `metal:0` | 572 µs on `mps` | 0.39× |
| `sum_to_shape` | 2048x2048 | 391 µs on `metal:0` | 118 µs on `cpu` | 0.30× |
| `asum` | 16777216 | 669 µs on `cpu` | 566 µs on `cpu` | 0.84× |
| `nrm2` | 16777216 | 521 µs on `cpu` | 506 µs on `cpu` | 0.97× |
| `scal` | 16777216 | 1.26 ms on `metal:0` | 1.10 ms on `cpu` | 0.87× |
| `matvec` | 4096x4096 | 622 µs on `cpu` | 622 µs on `cpu` | **1.00×** |
| `gemv_trans` | 4096x4096 | 709 µs on `metal:0` | 706 µs on `mps` | 0.99× |
| `ger` | 4096x4096 | 1.25 ms on `metal:0` | 1.08 ms on `cpu` | 0.86× |
| `gemm_strided_batched` | 64 x 256x256x256 | 952 µs on `metal:0` | 801 µs on `mps` | 0.84× |
| `transpose` | 2048x2048 | 459 µs on `metal:0` | 479 µs on `mps` | **1.04×** |
| `permute` | 32x64x32x64 | 456 µs on `metal:0` | 290 µs on `cpu` | 0.64× |
| `concat` | 2 x 2048x2048 | 654 µs on `metal:0` | 710 µs on `mps` | **1.08×** |
| `stack` | 2 x 2048x2048 | 660 µs on `metal:0` | 546 µs on `cpu` | 0.83× |
| `flip` | 2048x2048 | 387 µs on `metal:0` | 399 µs on `cpu` | **1.03×** |
| `roll` | 2048x2048 | 437 µs on `metal:0` | 298 µs on `cpu` | 0.68× |
| `pad` | 2048x2048 | 558 µs on `metal:0` | 377 µs on `cpu` | 0.68× |
| `pad_reflect` | 2048x2048 | 842 µs on `vulkan:0` | 192 µs on `cpu` | 0.23× |
| `repeat` | 1024x1024 x (2, 2) | 409 µs on `metal:0` | 286 µs on `cpu` | 0.70× |
| `tril` | 2048x2048 | 418 µs on `metal:0` | 331 µs on `cpu` | 0.79× |
| `triu` | 2048x2048 | 412 µs on `metal:0` | 330 µs on `cpu` | 0.80× |
| `gather` | 2048x2048 | 745 µs on `metal:0` | 578 µs on `cpu` | 0.78× |
| `index_select` | 2048x2048, 1024 rows | 154 µs on `cpu` | 88.2 µs on `cpu` | 0.57× |
| `diagonal` | 2048x2048 | 1.7 µs on `cpu` | 2.2 µs on `cpu` | **1.32×** |
| `depth_to_space` | 8x256x64x64, block 2 | 779 µs on `metal:0` | 696 µs on `mps` | 0.89× |
| `space_to_depth` | 8x64x128x128, block 2 | 835 µs on `metal:0` | 712 µs on `mps` | 0.85× |
| `embedding` | 50000x256, 16384 ids | 430 µs on `metal:0` | 418 µs on `mps` | 0.97× |
| `one_hot` | 65536 ids, 1000 classes | 4.05 ms on `vulkan:0` | 4.26 ms on `mps` | **1.05×** |
| `scatter` | 2048x2048 | 1.02 ms on `vulkan:0` | 996 µs on `cpu` | 0.97× |
| `scatter_reduce_sum` | 2048x2048 | 1.16 ms on `metal:0` | 1.21 ms on `cpu` | **1.04×** |
| `index_put_accumulate` | 4M + 1M values | 1.83 ms on `metal:0` | 1.59 ms on `mps` | 0.87× |
| `masked_select` | 2048x2048 | 2.51 ms on `metal:0` | 1.31 ms on `mps` | 0.52× |
| `masked_scatter` | 2048x2048 | 3.95 ms on `vulkan:0` | 2.28 ms on `mps` | 0.58× |
| `nonzero` | 2048x2048 | 2.76 ms on `metal:0` | 734 µs on `mps` | 0.27× |
| `unique` | 1M in [0, 4096) | 3.13 ms on `metal:0` | 2.88 ms on `mps` | 0.92× |
| `arange` | 16777216 | 776 µs on `vulkan:0` | 686 µs on `mps` | 0.88× |
| `full_like` | 2048x2048 | 327 µs on `metal:0` | 147 µs on `cpu` | 0.45× |
| `slice_scatter` | 2048x2048 | 715 µs on `cpu` | 591 µs on `cpu` | 0.83× |
| `select_scatter` | 2048x2048 | 355 µs on `cpu` | 188 µs on `cpu` | 0.53× |
| `diagonal_scatter` | 2048x2048 | 327 µs on `cpu` | 199 µs on `cpu` | 0.61× |
| `sort` | 2048x2048 | 5.74 ms on `metal:0` | 1.19 ms on `mps` | 0.21× |
| `sort_flat` | 1M | 2.45 ms on `metal:0` | 1.50 ms on `mps` | 0.61× |
| `argsort` | 2048x2048 | 5.75 ms on `metal:0` | 1.18 ms on `mps` | 0.21× |
| `searchsorted` | 65536 sorted, 1M values | 479 µs on `metal:0` | 502 µs on `mps` | **1.05×** |
| `bucketize` | 1M values, 1024 boundaries | 317 µs on `metal:0` | 367 µs on `mps` | **1.16×** |
| `unsorted_segment_sum` | 4M into 1024 | 3.39 ms on `metal:0` | 832 µs on `mps` | 0.25× |
| `unsorted_segment_max` | 4M into 1024 | 718 µs on `metal:0` | 1.13 ms on `mps` | **1.58×** |
| `segment_sum` | 4M into 1024 sorted | 836 µs on `metal:0` | 2.84 ms on `mps` | **3.40×** |
| `layer_norm` | 8192x1024 | 749 µs on `metal:0` | 741 µs on `mps` | 0.99× |
| `rms_norm` | 8192x1024 | 734 µs on `metal:0` | 722 µs on `mps` | 0.98× |
| `group_norm` | 32x64x32x32, 8 groups | 316 µs on `metal:0` | 195 µs on `cpu` | 0.62× |
| `instance_norm` | 32x64x32x32 | 307 µs on `metal:0` | 477 µs on `mps` | **1.55×** |
| `batch_norm` | 32x64x32x32, training | 1.56 ms on `metal:0` | 350 µs on `mps` | 0.22× |
| `mse_loss` | 2048x2048 | 983 µs on `metal:0` | 701 µs on `cpu` | 0.71× |
| `huber_loss` | 2048x2048 | 1.03 ms on `metal:0` | 650 µs on `cpu` | 0.63× |
| `smooth_l1_loss` | 2048x2048 | 980 µs on `metal:0` | 639 µs on `cpu` | 0.65× |
| `bce_with_logits` | 2048x2048 | 1.01 ms on `metal:0` | 1.86 ms on `mps` | **1.84×** |
| `kl_div` | 8192x1000 | 1.24 ms on `metal:0` | 2.44 ms on `mps` | **1.97×** |
| `cross_entropy` | 8192x1000 | 695 µs on `metal:0` | 912 µs on `mps` | **1.31×** |
| `nll_loss` | 8192x1000 | 54.2 µs on `cpu` | 7.7 µs on `cpu` | 0.14× |
| `accuracy` | 8192x1000 | 486 µs on `metal:0` | 391 µs on `mps` | 0.80× |
| `attention` | 8x8x1024x64 | 6.11 ms on `metal:0` | 5.77 ms on `mps` | 0.94× |
| `attention_causal` | 8x8x1024x64 | 3.57 ms on `metal:0` | 3.21 ms on `mps` | 0.90× |
| `lstm_cell` | 256x512 | 1.24 ms on `metal:0` | 700 µs on `mps` | 0.56× |
| `gru_cell` | 256x512 | 545 µs on `metal:0` | 542 µs on `mps` | 0.99× |
| `rnn_cell` | 256x512 | 321 µs on `cpu` | 320 µs on `mps` | 1.00× |
| `conv2d` | 16x64x56x56, 64 3x3 | 1.88 ms on `metal:0` | 984 µs on `mps` | 0.52× |
| `conv2d_stride2` | 16x64x56x56, 128 3x3 /2 | 1.11 ms on `metal:0` | 792 µs on `mps` | 0.71× |
| `conv2d_depthwise` | 16x64x56x56, 3x3 | 434 µs on `metal:0` | 439 µs on `mps` | **1.01×** |
| `conv1d` | 16x128x1024, 128 k3 | 1.09 ms on `metal:0` | 638 µs on `mps` | 0.59× |
| `conv_transpose2d` | 16x64x28x28, 32 4x4 /2 | 1.08 ms on `metal:0` | 1.18 ms on `mps` | **1.09×** |
| `conv_transpose1d` | 16x128x512, 64 k4 /2 | 436 µs on `metal:0` | 738 µs on `mps` | **1.69×** |
| `max_pool2d` | 16x64x112x112, 2x2 | 711 µs on `metal:0` | 652 µs on `mps` | 0.92× |
| `max_pool2d_3x3` | 16x64x112x112, 3x3 /2 | 767 µs on `metal:0` | 702 µs on `mps` | 0.92× |
| `max_pool2d_with_indices` | 16x64x112x112, 2x2 | 1.58 ms on `metal:0` | 925 µs on `mps` | 0.58× |
| `avg_pool2d` | 16x64x112x112, 2x2 | 681 µs on `metal:0` | 712 µs on `mps` | **1.05×** |
| `adaptive_avg_pool2d` | 16x64x56x56 to 7x7 | 260 µs on `metal:0` | 215 µs on `cpu` | 0.83× |
| `global_avg_pool2d` | 16x64x56x56 | 234 µs on `cpu` | 47.8 µs on `cpu` | 0.20× |
| `global_max_pool2d` | 16x64x56x56 | 245 µs on `metal:0` | 47.4 µs on `cpu` | 0.19× |
| `upsample_nearest2d` | 16x64x56x56 to 112 | 1.14 ms on `metal:0` | 764 µs on `mps` | 0.67× |
| `upsample_bilinear2d` | 16x64x56x56 to 112 | 1.37 ms on `metal:0` | 775 µs on `mps` | 0.56× |
| `einsum` | bij,bjk->bik 32x256 | 552 µs on `metal:0` | 495 µs on `mps` | 0.90× |
| `pairwise_squared_distances` | 4096x128, 4096x128 | 4.06 ms on `metal:0` | 4.73 ms on `mps` | **1.17×** |
| `sgd_momentum` | 4M | 977 µs on `metal:0` | 878 µs on `cpu` | 0.90× |
| `adam` | 4M | 2.55 ms on `metal:0` | 2.49 ms on `mps` | 0.98× |
| `adamw` | 4M | 2.79 ms on `metal:0` | 2.76 ms on `mps` | 0.99× |
| `clip_grad_norm` | 4 x 1M | 559 µs on `cpu` | 389 µs on `cpu` | 0.70× |
| `uniform` | 2048x2048 | 278 µs on `metal:0` | 281 µs on `mps` | **1.01×** |
| `normal` | 2048x2048 | 371 µs on `metal:0` | 297 µs on `mps` | 0.80× |
| `bernoulli` | 2048x2048 | 269 µs on `metal:0` | 221 µs on `mps` | 0.82× |
| `randperm` | 1M | 5.64 ms on `metal:0` | 1.35 ms on `mps` | 0.24× |
| `dropout` | 2048x2048 | 838 µs on `metal:0` | 485 µs on `mps` | 0.58× |
| `xavier_uniform` | 4096x1024 | 306 µs on `metal:0` | 294 µs on `mps` | 0.96× |
| `kaiming_normal` | 4096x1024 | 382 µs on `metal:0` | 318 µs on `mps` | 0.83× |

## Process memory

The most resident memory each benchmark process reached (`getrusage`), including the runtime itself: the
C++ binary against the Python interpreter with PyTorch loaded. The inputs of the largest case (two 16 M-element
vectors, 128 MB) are part of both.

| Device | Ours | PyTorch |
|---|---|---|
| `metal:0` / `mps` | 3953.1 MB | 2411.7 MB |
| `vulkan:0` / `mps` | 1730.3 MB | 2493.5 MB |
| `cpu` / `cpu` | 1782.4 MB | 2831.5 MB |

## What the tuning chose

The entries of `bench_tuning.txt` that the measured runs read (op | machine | user parameters | kernel
parameters | times: best and default).

```
dot | metal Apple M3 Pro | n=4096 unit=1 | no kernel | -
dot | vulkan Apple M3 Pro | n=4096 unit=1 | block=704 items=96 | best 160.3 us, default 170.5 us
dot | cpu Apple M3 Pro, 11 threads | n=4096 unit=1 | defaults | best 0.5 us, default 0.5 us
dot | auto Apple M3 Pro, 11 threads | n=4096 unit=1 | device=cpu | best 0.5 us, default inf us
dot | metal Apple M3 Pro | n=1048576 unit=1 | no kernel | -
dot | vulkan Apple M3 Pro | n=1048576 unit=1 | block=736 items=96 | best 234.0 us, default 250.1 us
dot | cpu Apple M3 Pro, 11 threads | n=1048576 unit=1 | defaults | best 34.2 us, default 34.2 us
dot | auto Apple M3 Pro, 11 threads | n=1048576 unit=1 | device=cpu | best 34.2 us, default inf us
dot | metal Apple M3 Pro | n=16777216 unit=1 | no kernel | -
dot | vulkan Apple M3 Pro | n=16777216 unit=1 | block=832 items=2 | best 1394.7 us, default 1416.1 us
dot | cpu Apple M3 Pro, 11 threads | n=16777216 unit=1 | defaults | best 1364.0 us, default 1364.0 us
dot | auto Apple M3 Pro, 11 threads | n=16777216 unit=1 | device=cpu | best 1364.0 us, default inf us
gemm | metal Apple M3 Pro | m=64 n=64 k=64 ta=0 tb=0 c=0 | defaults | best 192.2 us, default 192.2 us
gemm | vulkan Apple M3 Pro | m=64 n=64 k=64 ta=0 tb=0 c=0 | defaults | best 268.2 us, default 268.2 us
gemm | cpu Apple M3 Pro, 11 threads | m=64 n=64 k=64 ta=0 tb=0 c=0 | defaults | best 1.2 us, default 1.2 us
gemm | auto Apple M3 Pro, 11 threads | m=64 n=64 k=64 ta=0 tb=0 c=0 | device=cpu | best 1.2 us, default 192.2 us
gemm | metal Apple M3 Pro | m=256 n=256 k=256 ta=0 tb=0 c=0 | defaults | best 154.8 us, default 154.8 us
gemm | vulkan Apple M3 Pro | m=256 n=256 k=256 ta=0 tb=0 c=0 | defaults | best 257.9 us, default 257.9 us
gemm | cpu Apple M3 Pro, 11 threads | m=256 n=256 k=256 ta=0 tb=0 c=0 | defaults | best 26.6 us, default 26.6 us
gemm | auto Apple M3 Pro, 11 threads | m=256 n=256 k=256 ta=0 tb=0 c=0 | device=cpu | best 26.6 us, default 154.8 us
gemm | metal Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=0 c=0 | defaults | best 774.2 us, default 774.2 us
gemm | vulkan Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=0 c=0 | defaults | best 1311.8 us, default 1311.8 us
gemm | cpu Apple M3 Pro, 11 threads | m=1024 n=1024 k=1024 ta=0 tb=0 c=0 | defaults | best 1415.4 us, default 1415.4 us
gemm | auto Apple M3 Pro, 11 threads | m=1024 n=1024 k=1024 ta=0 tb=0 c=0 | device=metal:0 | best 774.2 us, default 774.2 us
gemm | metal Apple M3 Pro | m=2048 n=2048 k=2048 ta=0 tb=0 c=0 | defaults | best 4385.4 us, default 4385.4 us
gemm | vulkan Apple M3 Pro | m=2048 n=2048 k=2048 ta=0 tb=0 c=0 | defaults | best 7953.0 us, default 7953.0 us
gemm | cpu Apple M3 Pro, 11 threads | m=2048 n=2048 k=2048 ta=0 tb=0 c=0 | defaults | best 11430.7 us, default 11430.7 us
gemm | auto Apple M3 Pro, 11 threads | m=2048 n=2048 k=2048 ta=0 tb=0 c=0 | device=metal:0 | best 4385.4 us, default 4385.4 us
gemm | metal Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=1 c=0 | defaults | best 825.5 us, default 825.5 us
gemm | vulkan Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=1 c=0 | defaults | best 1338.0 us, default 1338.0 us
gemm | cpu Apple M3 Pro, 11 threads | m=1024 n=1024 k=1024 ta=0 tb=1 c=0 | defaults | best 1453.8 us, default 1453.8 us
gemm | auto Apple M3 Pro, 11 threads | m=1024 n=1024 k=1024 ta=0 tb=1 c=0 | device=metal:0 | best 825.5 us, default 825.5 us
gemm | metal Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=0 c=1 | defaults | best 851.3 us, default 851.3 us
gemm | vulkan Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=0 c=1 | bm=64 bn=64 bk=16 tm=8 tn=4 | best 1306.0 us, default 1309.7 us
gemm | cpu Apple M3 Pro, 11 threads | m=1024 n=1024 k=1024 ta=0 tb=0 c=1 | defaults | best 1547.6 us, default 1547.6 us
gemm | auto Apple M3 Pro, 11 threads | m=1024 n=1024 k=1024 ta=0 tb=0 c=1 | device=metal:0 | best 851.3 us, default 851.3 us
gemm | metal Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=0 c=2 | defaults | best 832.0 us, default 832.0 us
gemm | vulkan Apple M3 Pro | m=1024 n=1024 k=1024 ta=0 tb=0 c=2 | defaults | best 1302.0 us, default 1302.0 us
gemm | cpu Apple M3 Pro, 11 threads | m=1024 n=1024 k=1024 ta=0 tb=0 c=2 | defaults | best 1448.5 us, default 1448.5 us
gemm | auto Apple M3 Pro, 11 threads | m=1024 n=1024 k=1024 ta=0 tb=0 c=2 | device=metal:0 | best 832.0 us, default 832.0 us
gemm | metal Apple M3 Pro | m=1024 n=1024 k=64 ta=0 tb=1 c=0 | defaults | best 247.0 us, default 247.0 us
gemm | vulkan Apple M3 Pro | m=1024 n=1024 k=64 ta=0 tb=1 c=0 | defaults | best 369.0 us, default 369.0 us
gemm | cpu Apple M3 Pro, 11 threads | m=1024 n=1024 k=64 ta=0 tb=1 c=0 | defaults | best 185.4 us, default 185.4 us
gemm | auto Apple M3 Pro, 11 threads | m=1024 n=1024 k=64 ta=0 tb=1 c=0 | device=cpu | best 185.4 us, default 247.0 us
gemm | metal Apple M3 Pro | m=1024 n=64 k=1024 ta=0 tb=0 c=0 | defaults | best 270.0 us, default 270.0 us
gemm | vulkan Apple M3 Pro | m=1024 n=64 k=1024 ta=0 tb=0 c=0 | bm=32 bn=16 bk=16 tm=4 tn=4 | best 319.8 us, default 352.3 us
gemm | cpu Apple M3 Pro, 11 threads | m=1024 n=64 k=1024 ta=0 tb=0 c=0 | defaults | best 124.0 us, default 124.0 us
gemm | auto Apple M3 Pro, 11 threads | m=1024 n=64 k=1024 ta=0 tb=0 c=0 | device=cpu | best 124.0 us, default 270.0 us
```

## Findings

<!-- findings -->
**Rerun note.** The cases touched by the three latest rounds of GPU kernels were rerun on `metal:0` and
`vulkan:0` with 5 timed calls instead of 20 (20 for the few that looked slower, which were noise), one case
per process with a pause between, to keep the laptop's load down. The latest (2027-01-02): sort, argsort,
`sort_flat`, unique, randperm, both attentions and the strided copies (permute, repeat, depth/space, transpose,
flip, roll, pad, concat, stack, `bias_add`). Every other row is from the first full run.

**Overall.** On Metal we are faster than MPS in 99 of 201 ops, with a geometric mean of 0.92× (0.81× after the
first run, 0.89× after the round below). Vulkan, through MoltenVK on the same GPU, is at 0.77× (0.69×, 0.75×):
every dispatch there pays a translation layer, so it trails Metal on nearly every case. The CPU is at 0.53×,
unchanged, since the CPU was left alone.

**The latest round: the memory hierarchy** (ours, µs; PyTorch MPS in brackets):

| Op | Before | Metal now | Vulkan now | PyTorch | How |
|---|---|---|---|---|---|
| `conv_transpose2d` | 7106 | 1078 | 1592 | 1199 | the same implicit gemm, one pass per stride phase, no scatter |
| `conv_transpose1d` | 2140 | 436 | 687 | 780 | the same |
| `conv2d` | 3506 | 1875 | 2667 | 995 | simdgroup-matrix MMA (8×8 fragments) on Metal, next K slice prefetched to registers, padded shared rows |
| `conv2d_stride2` | 1993 | 1108 | 1576 | 792 | the same |
| `conv1d` | 1631 | 1087 | — | 665 | the same |
| `conv2d_depthwise` | 821 | 434 | 508 | 456 | direct kernel, 4 outputs of a row per thread |
| `var` | 668 | 258 | — | 284 | row cached in registers, subgroup shuffles instead of shared-memory trees |
| `std` | 397 | 298 | — | 267 | the same |
| `instance_norm` | 539 (Vulkan) | — | 372 | 477 | the same |

Three kernel-level changes are behind these, shared by all three GPU backends:
- **Warp-level folds.** The prelude now has `MF_SUBGROUP_FOLD` (shuffle-down across a SIMD-group or warp) and
  `MF_WORKGROUP_FOLD` (fold each subgroup, one shared slot per subgroup, fold again): 3 barriers for any
  block size instead of log₂(block). `dot`, `reduce`, `gemv` and `rows` use them. Vulkan now requires the
  subgroup shuffle extensions, which every desktop driver and MoltenVK has.
- **Rows in registers.** `rows` (softmax, layer/rms norm, var, logsumexp) reads each row once into up to 16
  registers per thread and makes its two or three passes from there; a row of up to 512 values is one
  SIMD-group, with no shared memory and no barrier.
- **Tiled convolution on the matrix units.** Forward and transposed convolution are one implicit-gemm kernel:
  64 × 64 tiles (64 × 128 without matrix units) in padded shared memory, the next K slice loaded into
  registers while the current one is multiplied, and the tap index advanced with carries instead of divisions.

**Training and gemm.** On Metal the same MMA tiling is a general gemm kernel (`kernels/gemm.h`): it takes any
strides, a C and transposes, so it replaces MPS where MPS needs a copy or an extra pass (bias rows, transposed
weights, strided views); MPS keeps large plain products, where it is ahead. Gemms with few output tiles and a
long k (weight gradients: 32 × 27 over 65536) now split k across up to 64 workgroups and sum the slices, on
Metal as on Vulkan: that gemm went from 993 µs (Vulkan) and 718 µs (MPS) to 332 µs. Activation backward
passes (gelu, silu, relu, tanh, sigmoid) are one fused elementwise op each instead of up to 12: gelu's forward
and backward went from 2324 to 988 µs. `client/train_bench` steps, before → now (µs):

| Model | Metal | Vulkan |
|---|---|---|
| MLP | 2851 → 2152 | 2678 → 2522 |
| CNN | 7675 → 5243 | 17352 → 6941 |
| Transformer | 10552 → 8598 | 12100 → 11036 |

**The round before: dedicated kernels** (ours on `metal:0`, µs; PyTorch in brackets):

| Op | First run | Now | PyTorch | How |
|---|---|---|---|---|
| `conv2d_depthwise` | 9990 | 803 | 456 | direct kernel, a thread per output |
| `conv2d` | 10596 | 3580 | 995 | implicit gemm, 64 × 128 tiles in shared memory |
| `max_pool2d_3x3` | 6125 | 734 | 717 | `pool` kernel, padding by bounds checks |
| `max_pool2d_with_indices` | 10695 | 1596 | 925 | the same, with the index |
| `upsample_bilinear2d` | 9737 | 1404 | 784 | coordinates computed in the kernel |
| `segment_sum` | 1.6 s | 727 | 2470 | a workgroup per segment |
| `softmax` 4096² | 5200 | 498 | 621 | `rows` kernel, one pass per row |
| `var`, `std` | 767 | 370 | 270 | `rows` kernel |
| `tril`, `triu` | 1100 | 340–410 | 350 | `triangle` kernel, no mask tensor |
| `sort` | 9234 | 5949 | 1276 | 2048-element chunks in shared memory, 32-bit indices |

**Where we are still far behind**, and why:
- **Sort of long lines: a radix sort now (`sort_flat` 0.22× → 0.64×, unique 0.29× → 0.96×).** A line longer
  than the bitonic network's 2048-element chunk goes through kernels/radix.h: 4-bit digits, each pass a count
  per tile, a scan of the counts and a move that orders each tile by digit in shared memory first, so its
  writes are coalesced. i64 keys skip the passes of digits every element shares (unique's small values take 3
  of 16). Still behind: 32-bit keys take 8 passes where PyTorch's 8-bit digits take 4, and lines of up to 2048
  (`sort` and `argsort` of 2048 × 2048, 0.2×) still take the bitonic network. randperm (0.26×) sorts 56-bit
  keys, 14 passes.
- **Dense convolution (0.5–0.7×).** Now on the matrix units too, but MPS's convolution still has a better
  register blocking and picks per-shape kernels (Winograd for 3×3). Transposed convolution is now ahead (1.1–1.8×).
- **Attention on Apple GPUs is one kernel now (0.48× → 0.94×, causal 0.28× → 0.90×; 528 MB → 16 MB).**
  kernels/attention.h never stores the [L, S] scores: 64 queries a workgroup, both products on the SIMD-group
  matrix units, the softmax on the matrices' registers, and the key tiles past a causal row's last visible key
  skipped. Vulkan (and CUDA) keep gemm, softmax, gemm, so `vulkan:0` is still at 0.3–0.5×. What moved it: 64
  queries a workgroup instead of 32 halved the key and value reads (6.0 ms from 10.4); 128, or prefetching
  the next tiles into registers, cost more occupancy than they saved.
- **Strided copies divide by multiplying (permute 0.78× → 0.98×, depth_to_space 0.78× → 1.21×).** The map
  kernel walks an index through each dimension; a hardware division per dimension was most of a rank-4 to
  rank-6 copy's time. Each dimension now has a magic number (Granlund–Montgomery, exact for every 32-bit
  index): a multiply-high, an add and two shifts. repeat (0.88×) and `space_to_depth` (0.85×) are closer; pad
  still runs a fill and then a copy (0.71×).
- **`batch_norm`, `nonzero`, `unsorted_segment_sum`, `softmax_columns` (0.25–0.4×).** Each is still several
  generic kernels (means over non-last axes, a count then a compaction, atomics). Each would want its own
  kernel.

**Where we are ahead:** sorted `segment_sum` (3.4×), many elementwise ops (`softsign`, `cosh`, `isinf`,
`squared_relu`: 1.8–2.7×, where PyTorch launches several kernels or converts types), the fused losses
(`kl_div`, `bce_with_logits`: 1.8–2.0×), `softmax` (1.2×) and pooling (about even).

**Two result mismatches, both expected:**
- **`dropout` on Metal** differs by 1.05e-3, just above the 1e-3 tolerance. Its random mask differs from
  PyTorch's by design (ours is a hash of seed and index), so only the statistics can match.
- **`sum_all` on Vulkan** gives −1.08536 where the exact sum (computed in double) is −1.08398. The 4M inputs
  cancel to about 1, so float32 rounding in the partial sums dominates: Metal (−1.08400) and the CPU
  (−1.08398) land closer, PyTorch at −1.08405. This is rounding, not a wrong kernel.

**Untested:** CUDA. The kernels compile against a mock of CUDA, but nothing here has run on an NVIDIA GPU.

