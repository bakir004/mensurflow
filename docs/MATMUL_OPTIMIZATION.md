# Matmul optimization log

Goal: float32 CPU `matmul` as fast as OpenBLAS, then faster. This file records each improvement, what it
does and why, and the numbers measured. It is updated as the work goes on.

**All numbers are GFLOP/s (`2*n^3 / time`) for square matrices, from single runs on one machine:
Ryzen 9 5900X (12 cores, 24 threads, 512 KB L2 per core), MSVC Release, OpenMP, no
`MENSURFLOW_NATIVE`. They are noisy (a few percent, and much more for OpenBLAS at 24 threads).** The
i7-10510U laptop has not been measured yet. OpenBLAS is the prebuilt 0.3.34 x64 release, run through
`cblas_sgemm`.

## Summary of improvements

| # | Improvement | What it changes | Measured effect |
|---|---|---|---|
| 1 | OpenBLAS comparison benchmark | A reference to measure against, at the same thread counts | OpenBLAS: about 100 GFLOP/s on 1 thread, 650-1000 on 24 threads |
| 2 | Packed 6x16 AVX2/FMA kernel (1 thread) | Register tile plus packed A and B panels instead of the i-k-j loop | 22 -> 100 GFLOP/s at n = 1024 (4.5x), equal to OpenBLAS |
| 3 | Run-time AVX2/FMA detection | The kernel is chosen on the CPU it runs on, with a safe fallback | Same binary works on CPUs without AVX2 |
| 4 | Threaded version (tiles of C) | Packing and compute shared across threads, no locks | 1 -> 24 threads: 100 -> 880-1000 GFLOP/s at n = 2048 |
| 5 | Reusable packing buffers | No allocation and page faults on every call | n = 128, 1 thread: 42 -> 85 GFLOP/s |
| 6 | Fewer threads for small products | Each thread needs at least 512K multiply-adds | n = 128, 24 threads: 53 -> 111-131 GFLOP/s |
| 7 | Cache-aware block sizes | KC = 1024, MC = 240, NC from the L3 size and 16 tiles per thread when the L2 is 512 KB or more, all from CPUID cache sizes | +3% to +30% at 8-24 threads in the sweeps; n = 2048 on 1-8 threads moved from 0.88x-0.97x to 0.94x-0.99x of OpenBLAS |
| 8 | Wired into `mensurflow::matmul` | The CPU backend uses the packed kernel when AVX2 is available | Public `matmul` gets all of the above |
| 9 | Fair benchmark methodology | Pause before each timed call so spinning worker threads do not steal cores | Removed a false "behind OpenBLAS" gap (376 vs 620 GFLOP/s at n = 1024, 8 threads) |
| 10 | Tuning tools | `gemm_tune_benchmark` and `set_packed_gemm_blocking()` | Makes the block-size sweeps repeatable on any machine |
| 11 | Other micro-kernel tile shapes | 6x16 unrolled, 4x24 and 12x8 kernels, selectable per call, all tested | None is faster than 6x16 on this CPU (4x24: 0.92x-0.99x, 12x8: 0.79x-0.95x, unrolled: 0.75x-0.85x); kept as tile variants for the autotuner |
| 12 | Register-level analysis and measured FMA peak | Disassembly of every kernel plus a register-only FMA benchmark (`fma_peak_benchmark`) | 6x16 has no spills and runs at 90-93% of the measured 112 GFLOP/s per-core peak (the 135-145 estimate was wrong: the core holds about 3.5 GHz under AVX2); the unrolled variant spills, which explains its slowdown |
| 13 | Hand-vectorized packing | AVX2 `pack_a` (8 x 8 register transpose) and `pack_b` (256-bit copies) replace scalar loops | Packing 3.0-3.6x (A) and 1.4-2.3x (B) faster alone; 1-6% faster matmul end to end; 106 GFLOP/s on 1 thread at n = 1024 (95% of peak) |
| 14 | Threading: pinning, placement, loop order | Each thread pinned to its own physical core (adjacent cores first), strategy 1 (one parallel region), A panel kept in L1, 16 tiles per thread, no SMT threads for small products | Removes a random 40-45% slowdown (n = 2048, 12 threads: 597 -> 1036); placement on one chiplet +3-45% at 2-6 threads; loop order +4-7% at n = 2048; 4 strategies compared, 3 kept as options |
| 15 | Strided operands | The packing step reads transposed, sliced and padded matrices in place (new fast paths for transposed A and B); `matmul` no longer copies them to contiguous memory on the CPU | Transposed operands 2.5-3.8x faster (one operand), 4.0-6.6x (both, the backward pass); same speed as contiguous; leading dimension (n, n+16, n+1) makes no difference |
| 16 | Packing overlapped with compute (strategy 4, now the default), KC = 768 | The next K step is packed into a second buffer while this one is multiplied: one barrier per step instead of two | Barrier wait 4-7% -> 1.4-3%; +3-12% over strategy 1 at n = 1536-4096 (n = 4096, 24 threads: 1147 -> 1208 GFLOP/s in the thread benchmark) |
| 17 | Team split by chiplet for small products (strategy 5) | Each L3 domain computes its own columns of C from its own copy of A and its own B panels; used automatically below 2^29 multiply-adds | n = 256-768 on 12 threads: +11% to +23% (n = 512: 677 -> 811 GFLOP/s) |
| 18 | Multi-panel `pack_b` | B is packed 4 panels per pass over the rows, so each source row is read as a run of 4 cache lines | Packing B alone 1.5-1.9x faster; no measurable end-to-end change with threads (packing is DRAM-bound there and already hidden by 16) |
| 19 | Approaches measured and rejected | Tiles per thread re-swept for strategy 4; masked edge tiles considered | 16 tiles stays best; partial edge tiles cost at most 2% (n = 1025, 2047), not worth a kernel |
| 20 | Manual unrolling and broadcast placement in the 6x16 kernel | 8 new variants (unrolled x2/x4, broadcasts pipelined one row ahead in the 16th register, with and without a compiler fence), a kernel-only benchmark, assembly of each | The default kernel already runs at 97.7% of the core's FMA peak by itself. Unrolling without a fence spills (64-75% of peak); with the fence it is spill-free but equal (98.0%, noise); pipelining costs ~1%. Default unchanged |
| 21 | Prefetching, second round (write-intent C prefetch now the default) | 6 kernel prefetch modes, 4 between-tile modes, prefetch in the B packer; also fixed `gemm_tune_benchmark` (variants started from a blank configuration, not the defaults) | PREFETCHW of the C tile before the depth loop: 0 to +3.5% (n = 1024, 12 threads: 914 -> 942 GFLOP/s), never more than 0.7% behind. B prefetch, next-tile and next-A-panel prefetch: no gain or worse |
| 22 | Own thread pool instead of the OpenMP region (now the default) | `thread_pool.hpp/.cpp`: persistent workers that spin for 2 ms (50 ms since section 33) after a call and then sleep, each on its own condition variable; workers outside the current team sleep at once; a spin barrier. OpenMP stays as the fallback for nested and concurrent calls | n = 512 on 12 threads 802 -> 940 GFLOP/s (+17%), n = 1024 +3% (and +34% after idle time); small rectangular products up to 2x (mlp 784->512, batch 64: 329 -> 663) |
| 23 | Neural-network shapes: benchmark and private B packing | `gemm_shapes_openblas_benchmark` (21 products a network makes); for products with few rows each thread packs a few B panels into its own L2-sized buffer and uses them at once, instead of writing all of packed B through L3 or memory; the packer prefetches 8 rows ahead | m = 32, n = k = 4096: 173 -> 430 GFLOP/s (OpenBLAS 389); logits 64x32000x768: 255 -> 629; one thread 64 -> 86. The three shapes that lost to OpenBLAS (0.43x, 0.69x, 0.85x) now win |
| 24 | One row (batch 1) without packing; pinning from 4M multiply-adds | `row_times_matrix`: B read in place, four rows per pass, threads split the columns | mlp 784->512 at batch 1: 8 -> 38 GFLOP/s (12x OpenBLAS); 784x512x16 on 12 threads 124 -> 271. All 21 shapes ahead of OpenBLAS, geometric mean 1.88x; square sizes 42 of 42 |
| 25 | Balance: equal column blocks, static tiles, finer row tiles, more threads for small products, a caller that shares a worker's core | `balanced_nc`; `static_items` (each thread owns a fixed run of the tiles); `fine_rows`; `min_macs_per_thread` 256K; `pool_run` can leave out the worker on the caller's core; `thread_pool_benchmark`; first run at n = 8192; 4 input-gradient shapes | n = 8192 on one thread 87 -> 107 GFLOP/s (was 0.83x OpenBLAS). 32x4096x4096 430 -> 455-540; weight gradients 872 -> 1052 and 271 -> 478; attention scores 145 -> 241; conv 196 px 702 -> 952; n = 256 on 12 threads 593 -> 746. 25 of 25 shapes ahead (geometric mean 1.94x), squares 49 of 49 up to n = 8192 |
| 26 | Chiplets divide the rows for narrow outputs; B packed once and reused | `split_rows`: with few B panels each chiplet packs only its rows of A instead of a copy of all of it. `pack_b_f32` / `matmul_f32_prepacked` / `PackedB`: the weights of a layer in inference are packed once | Convolutions as im2col: 3136 px 667-816 -> 945-960 GFLOP/s, 12544 px 574-600 -> 811-886, and stable. 25 shapes: geometric mean 2.01x. Prepacked: batch 16 405 -> 548, 32x4096x4096 527 -> 812, logits 672 -> 915; none slower |
| 27 | MKL and AOCL-BLIS added to the shapes benchmark (a measurement, no kernel change) | `gemm_shapes_openblas_benchmark` loads MKL 2026.2 and AOCL-BLAS 5.2 at run time and times them next to OpenBLAS, each at its best of 7 thread counts, with and without their threads bound to cores | Ahead of MKL on 25 of 25 shapes (geometric mean 1.76x) and of OpenBLAS on 25 of 25 (1.86x). Against AOCL-BLIS: 1.29x, ahead on 19, level on 2, behind on 4 (512->10 0.63x, logits 0.83x, conv 12544 px 0.88x, weight gradient 4096x4096 0.94x) |
| 28 | The shapes where AOCL-BLIS was ahead: narrow outputs as dot products, independent rows, smaller private B chunks, tiles that fit the L2 at a short depth, both hardware threads for short depths | `narrow`, `independent_rows`, `tile_fit` in `PackedGemmBlocking`; the private B chunk is a fifth of the L2 on a team; `smt_max_depth` | 64 x 10 x 512: 38 -> 70 GFLOP/s (AOCL 60). Logits 64 x 32000 x 768: 660 -> 811 (AOCL 816, level). Conv 12544 px: 895 -> 1058 (AOCL 924). Weight gradient 4096 x 4096 x 256: 1056 -> 1141 (AOCL 1099). All 25 shapes: 1.35x AOCL-BLIS (was 1.29x), ahead on 24 and level on 1; 1.85x MKL, 1.99x OpenBLAS |
| 29 | How large network products get, and whether our shapes are realistic (research, no measurement) | Published layer sizes (Llama 3, GPT-3, ViT, ResNet) and DeepBench's 160 training GEMMs compared with our 25 shapes | All 25 shapes are real layers; the square sweep to 8192 covers DeepBench's largest near-square cases. Not covered: widths 4096-16384, feed-forward 14336+, vocabulary 128000, more than 12544 rows, depth 500000 |

## The improvements, explained

### 1. OpenBLAS comparison benchmark

`benchmarks/blas/matmul_openblas_benchmark.cpp` runs our sequential loop, our old blocked-parallel kernel,
the new packed kernel and OpenBLAS side by side at the same thread counts and prints a `vs obl` column
(OpenBLAS time / this row's time, so 1.00 means as fast as OpenBLAS). Every result is checked against the
sequential reference before it is timed. CMake builds it when OpenBLAS is found (`-DOPENBLAS_ROOT=...`,
option `MENSURFLOW_OPENBLAS`). How to set it up: [BENCHMARKING.md](BENCHMARKING.md).

### 2. Packed 6x16 AVX2/FMA micro-kernel (the Goto/BLIS design)

The old kernel computed one row of C at a time, loading and storing C for every product. The new one
(`src/backends/cpu/ops/gemm/gemm_packed.cpp`) works like BLIS and OpenBLAS:

| Piece | What it is | Why it is fast |
|---|---|---|
| Register tile | A 6 x 16 block of C held in 12 of the 16 AVX2 registers for the whole depth loop | C is read and written once per tile, not once per product; each loaded B vector feeds 6 FMAs |
| Packing | A is copied into 6-row panels and B into 16-column panels, in the exact order the kernel reads them | The kernel streams through memory in order: no strides, no cache conflicts |
| Zero padding | Panels are padded to full size | The kernel never branches on edges; partial tiles are computed in full and only the valid part is copied out |
| Five loops | NC columns, KC depth, MC rows, then the 16-wide and 6-tall panels | A block of A stays in L2, a block of B in L3, one B panel in L1 |
| FMA | `_mm256_fmadd_ps` | 2 FMA units x 8 floats x 2 flops = 32 flops per cycle per core at best |

Single-thread results (Ryzen 9 5900X):

| n | old sequential loop | packed | OpenBLAS, 1 thread | packed / OpenBLAS |
|---|---|---|---|---|
| 64 | 20.7 | 67 | 53 | 1.26x |
| 128 | 22.9 | 85 | 72 | 1.17x |
| 256 | 23.0 | 96 | 88 | 1.09x |
| 512 | 22.5 | 100 | 97 | 1.04x |
| 1024 | 22.2 | 102 | 101 | 1.00x |
| 2048 | 21.8 | 100 | 103 | 0.97x |

The measured peak of one core is 112 GFLOP/s (section 12), so the kernel reaches 90-93% of it.

### 3. Run-time CPU detection

The kernel is compiled with AVX2/FMA intrinsics but only used when `CPUID` and `XGETBV` say the CPU and
the OS support them (`packed_gemm_supported()`). On a CPU without them, or on a non-x86 build, the
backend keeps the old kernels. This keeps one portable binary, which is why `MENSURFLOW_NATIVE` stays off.
With GCC or Clang the kernel function carries a `target("avx2,fma")` attribute instead of a global flag.

### 4. Threaded version

`matmul_f32_packed_parallel` splits the work without locks. This is the first version (strategy 0 in section
14; the default is now strategy 1, the same work in a single parallel region). Per (NC, KC) step:

1. One parallel loop packs all panels of B and all panels of A.
2. A second parallel loop hands out tiles of C (an MC-row block times a group of B panels) with dynamic
   scheduling. Every thread reads the shared packed A and B and writes only its own tile of C.

Groups of B panels are sized to give about `tiles_per_thread` tiles per thread, so small matrices (a
single row block) are split along the columns instead. It uses the repository's
`MENSURFLOW_PARALLEL_FOR` macro (and, from section 14 on, `MENSURFLOW_PARALLEL_REGION`, `MENSURFLOW_FOR` and
`MENSURFLOW_BARRIER` from `threads.hpp`), so there are no raw pragmas in the kernel.

| n | threads | old blocked parallel | packed parallel | OpenBLAS |
|---|---|---|---|---|
| 512 | 8 | 25 | 514 | 494 |
| 512 | 24 | 63 | 647 | 481 |
| 1024 | 8 | 47 | 624 | 662 |
| 1024 | 24 | 55 | 880 | 965 |
| 2048 | 8 | 41 | 670 | 764 |
| 2048 | 24 | 60 | 857 | 645 |

(Old blocked parallel numbers are from the first OpenBLAS comparison run; the others from the final
run with the fair methodology below.)

### 5. Reusable packing buffers

The packed buffers were allocated and freed on every call. Fresh memory has to be page-faulted in, which
cost as much as the multiplication itself for small matrices. The buffers are now thread-local, grown on
demand and kept between calls (freed when the calling thread exits). Cost: some memory stays allocated
per calling thread after a large call.

| n = 128 | before | after |
|---|---|---|
| 1 thread | 42 GFLOP/s (0.58x OpenBLAS) | 85 GFLOP/s (1.17x OpenBLAS) |

### 6. Fewer threads for small products

Waking and joining threads costs more than the work they share when the product is small. At n = 128 the
kernel was fastest on 4 of 24 threads. Each thread now needs at least 512K multiply-adds
(`min_macs_per_thread`), so the thread count is `min(max_threads, multiply-adds / 512K)`.

| n = 128, 24 threads | before | after | OpenBLAS |
|---|---|---|---|
| GFLOP/s | 53 | 111-131 | 56-59 |

### 7. Cache-aware block sizes

The block sizes were swept in three rounds on the Ryzen 9 5900X (L1d 32 KB, L2 512 KB per core, L3 32 MB),
each time re-timing the best five against the default in interleaved rounds. CPUID gives the cache sizes
(`CacheSizes cpu_cache_sizes()`; Intel leaf 4, AMD leaf 0x8000001D) and the defaults are derived from them.

| Round | What was swept | Finding |
|---|---|---|
| 1 | 1 thread; MC 120-720, KC 256-1024, NC 2048-8160; n = 1024, 2048 | Flat: every setting within 2% (KC 1024 marginally best). One thread is limited by the micro-kernel, not by cache blocking |
| 2 | 8 and 24 threads; MC 240-720, KC 384-1024, NC 4080-8160, 4/8/16 tiles per thread; n = 2048, 4096 | KC = 1024 and 16 tiles per thread win everywhere (+3% to +30% over the old default); NC = 8160 helps at n = 4096; MC 240-720 about equal |
| 3 | 8 and 24 threads; KC 1024-2048, 16-64 tiles per thread | Plateau: KC 1024 to 2048 and 16 to 64 tiles per thread equal within noise |
| extra | Software prefetch (C tile, and A/B panels 8 steps ahead), 1 and 24 threads | No effect (1005-1008 GFLOP/s in all three modes); left off (`prefetch = 0`), the option stays for other CPUs. Revisited in section 21: a write-intent prefetch of the C tile is now on |

Parameter by parameter:

| Parameter | Chosen | Why |
|---|---|---|
| KC (depth step) | 1024 | Fewer pack-and-barrier steps in the threaded version and fewer passes over C. It works even though the 240 x 1024 block of A (960 KB) is larger than the L2: the panels are read in order and the hardware prefetcher keeps up. So "A block fits L2" is not the binding rule on this CPU |
| NC (columns of B) | L3 / (KC x 4 bytes), rounded down to a multiple of 16, clamped to 4080..8160 | NC = 8160 with KC = 1024 is a 33 MB block of B, about the size of the 32 MB L3. Measured NC 1024 to 4080 are flat; 8160 helps at n = 4096 |
| MC (rows of A) | 240 | 240 to 720 are equal within noise; the smaller value gives more row blocks and so better tile balance |
| Tiles per thread | 16 | 16 to 64 are equal; fewer (4, 8) were slower at 24 threads |

| L2 per core | MC | KC | NC | tiles per thread |
|---|---|---|---|---|
| 512 KB or more (this Ryzen) | 240 | 1024 | L3-derived, 8160 here | 16 |
| smaller, or not detected | 168 | 256 | 4080 | 4 (BLIS's Haswell values) |

The small-L2 row is a conservative default, not a measured optimum: a 240 x 1024 block is far too big
for a 256 KB L2 without being measured, so the laptop still needs its own sweep.

End to end (`matmul_openblas_benchmark`, pauses between measurements), the packed kernel against OpenBLAS
after this change:

| n | threads 1-8 | threads 12 | threads 24 |
|---|---|---|---|
| 128 | 1.08x-1.62x | 1.58x | 1.59x |
| 256 | 1.08x-1.22x | 1.68x | 2.23x |
| 512 | 1.01x-1.07x | 1.12x | 1.50x |
| 1024 | 1.00x-1.04x | 1.06x | 0.95x |
| 2048 | 0.94x-0.99x | 1.25x | 1.56x |

Before this change n = 2048 on 1-8 threads was 0.88x-0.97x.

### 8. Wired into `mensurflow::matmul`

`src/backends/cpu/backend.cpp` calls `matmul_f32_packed_parallel` (OpenMP build) or `matmul_f32_packed`
(no OpenMP) when AVX2/FMA is available, and the old kernels otherwise. All 18 tests pass. Results can
differ from the old kernels in the last bits because the packed kernel uses fused multiply-adds; the
tests compare against a float64 reference with a tolerance.

### 9. Fair benchmark methodology

The first comparison made the packed kernel look about 10% behind OpenBLAS at 4-8 threads. Part of that
was the benchmark: OpenBLAS's and OpenMP's worker threads keep spinning after a call and take cores and
SMT execution units from whatever is timed next. The same kernel read 376 GFLOP/s at n = 1024 with 8
threads right after an OpenBLAS call, and 620 after a pause. `settle()` now sleeps 500 ms before every
measurement so each library starts from idle threads. Results measured without the pause are not
comparable with the ones above.

A first guess for the slow n = 128 case (OpenBLAS threads spinning) was tested and rejected: the cause
was the per-call buffer allocation (improvement 5).

### 10. Tuning tools

| Tool | Use |
|---|---|
| `gemm_tune_benchmark key=list ...` (`threads=`, `sizes=`, `mc=`, `kc=`, `nc=`, `tiles=`, `prefetch=`, `shape=`, `pack=`); `gemm_thread_benchmark` for the threading options | Sweeps any combination of block sizes, re-times the best five and the default alternately, prints the confirmed best and the CPU's cache sizes |
| `set_packed_gemm_blocking()` / `packed_gemm_blocking()` | Sets and reads the block sizes at run time (not thread-safe; for tuning only) |
| `gemm_packed_test` | Checks the sequential and threaded kernels against a float64 reference on 22 shapes around every tile and block edge, at 1, 2, 3, 8 and 24 threads |

### 11. Micro-kernel tile shapes

Cache blocking is exhausted, so the next lever is the register tile itself. An AVX2 core has 16 vector
registers; a tile of MR x NR floats needs MR x NR / 8 accumulators, NR / 8 registers for the B row and one
for the broadcast A value. All shapes below keep 12 accumulators (96 floats of C) and differ in how many
loads each FMA needs. The shape is chosen with `PackedGemmBlocking::shape`; packing, edge handling and the
threaded driver work for any shape, and `gemm_packed_test` checks every shape (also with tiny block sizes
that force all block edges on small matrices).

| Shape | Registers | Loads per 12 FMAs | `shape` | n = 256..2048, 1 thread | 8-24 threads (n = 1024, 2048) |
|---|---|---|---|---|---|
| 6 x 16 (baseline) | 12 acc + 2 B + 1 = 15 | 8 | 0 | 95-104 GFLOP/s | best, 1.00x |
| 4 x 24 | 12 acc + 3 B + 1 = 16 | 7 | 2 | 0.97x-0.99x of the baseline | 0.92x-0.97x |
| 12 x 8 | 12 acc + 1 B + 1 = 14 | 13 | 3 | 0.89x-0.91x | 0.79x-0.95x |
| 6 x 16, depth loop unrolled x4 | 15 | 8 | 1 | 0.75x-0.79x | 0.79x-0.85x |

Findings:

- The baseline 6 x 16 is the fastest at every size and thread count. 4 x 24 is close (it has the fewest
  loads per FMA, but the 3-vector B row and 4-row A panel cost more elsewhere) and 12 x 8 pays for 13
  loads per 12 FMAs.
- Manual 4x unrolling made the kernel about 25% slower. Not investigated: the MSVC code generation for
  the unrolled body (instruction order or register allocation) is the suspect, and the disassembly has
  not been read.
- The other shapes are kept as tile variants. They are what the autotuner in the weekly plan can choose
  between on CPUs where the ranking may differ (for example a CPU with fewer load ports, where 4 x 24 could
  win). On this Ryzen no variant beats the baseline.
- The last runs happened while the machine was slower than earlier ones (the 8-thread n = 2048 rate was
  about 400 instead of 700 GFLOP/s), so the absolute multi-thread numbers of this experiment are not
  comparable with the other tables; the ranking was identical in every run.

### 12. Register-level analysis: the micro-kernel is at the hardware limit

Two measurements settle how much the micro-kernel can still give.

**The real FMA peak.** `fma_peak_benchmark` runs independent AVX2 FMAs on registers only (no loads or
stores) with the same compiler:

| Accumulators (1 thread) | GFLOP/s | Reading |
|---|---|---|
| 1 | 14.0 | One dependent chain: an FMA every 4 cycles, so the core runs at about 3.5 GHz under AVX2 load |
| 4 | 55.9 | Scales linearly: latency bound |
| 8 | 111.7 | Saturates: 2 FMA units x 4-cycle latency need 8 independent chains |
| 10, 12, 14 | 111.8 | Flat: more chains add nothing |

| Threads (12 accumulators each) | GFLOP/s | Per thread |
|---|---|---|
| 1 | 111.7 | 111.7 |
| 4 | 443.9 | 111.0 |
| 12 (one per physical core) | 1318.6 | 109.9 |
| 24 (SMT) | 1333.0 | 55.5 |

So the peak is **112 GFLOP/s per core and about 1320 GFLOP/s for the chip**; the second SMT thread of a
core adds nothing to a kernel that is already FMA-bound. The earlier estimate of 135-145 GFLOP/s per core
assumed a boost clock this machine does not hold under AVX2 load.

**The generated code** (`dumpbin /disasm` of `gemm_packed.obj`):

| Kernel | Registers in the loop | Spills | Loop body |
|---|---|---|---|
| 6 x 16 | 12 accumulators `ymm3..ymm14`, B in `ymm1/2`, broadcast in `ymm0` | none | 2 loads, 6 broadcasts, 12 FMAs, 2 pointer `lea`, `sub`, `jne` (23 instructions) |
| 4 x 24 | 12 accumulators, 3 B, 1 broadcast: all 16 registers | none | 3 loads, 4 broadcasts, 12 FMAs, 4 bookkeeping |
| 12 x 8 | 12 accumulators, B, broadcast | none | 1 load, 12 broadcasts, 12 FMAs, 4 bookkeeping |
| 6 x 16 unrolled x4 | needs more than 16 | **yes: about a dozen accumulators stored to and reloaded from the stack every iteration** | spill traffic explains its 25% loss |

A depth step of the 6 x 16 kernel needs 6 cycles on the two FMA units and about 4 cycles to issue its 23
instructions, so it is FMA bound: loop unrolling and prefetching cannot help (and measured no gain). The
fixed per-call costs (saving `xmm6..xmm14` as the Windows ABI requires, the per-row `accumulate` test)
are below 1% at KC = 1024.

**Efficiency against the measured peak (n = 1024-2048):**

| Threads | Packed | OpenBLAS | Peak | Packed efficiency |
|---|---|---|---|---|
| 1 | 100-104 | 101-104 | 111.8 | **90-93%** |
| 12 | 906-922 | 724-872 | 1319 | 69-70% |
| 24 | 880-1037 | 664-974 | 1333 | 66-78% |

Conclusion: single-threaded, the register-level work is finished: the kernel is within about 7% of what the
hardware can do, and the small remainder is packing (around 3% at n = 2048) and C updates. The headroom
that is left is in the threaded version (66-78% of the chip's peak): packing, the barrier between packing
and compute for every K block, and tile balance.

### 13. Hand-vectorized, register-aware packing

The disassembly (section 12) showed both packing loops were plain scalar code: one `mov` load and one `mov`
store per float, an `imul` per element for the strided A writes, and a `memset` call for padding. They are
now written with AVX2 intrinsics in `src/backends/cpu/ops/gemm/gemm_pack.hpp`.

| Packer | Technique | Registers |
|---|---|---|
| `pack_b` (copy 16 / 24 / 8 contiguous floats per depth step) | 256-bit loads and stores, 4 depth steps per iteration, all loads before all stores | 4 x (NR / 8) = 8 (NR = 16) to 12 (NR = 24) of 16 |
| `pack_a` (6-row panels; a transpose, A rows become columns of 6) | 8 x 8 in-register transpose (`unpacklo/hi`, `shuffle`, `permute2f128`), 8 depth steps per iteration. Rows 6 and 7 do not exist, so they are constant zeros that fold away | up to the full 16 ymm, no spills |

Details that matter:

- Column q of the transposed block (depth step p + q) holds 6 valid floats. A 256-bit store writes 8, so
  the two extra floats land in the next slot and are overwritten by the next store; the last column of each
  block is written as 4 + 2 floats so that nothing beyond the panel is touched. This is required because
  the threaded driver packs different panels on different threads.
- Partial panels (fewer than 6 rows or 16 columns) and depth tails use the scalar code with zero padding.
- Other micro-kernel shapes: `pack_b` is vectorized for NR = 8, 16, 24; `pack_a` only for MR = 6 (4 and
  12 use the scalar packer, which is fine for variants that are not the default).
- `scalar_pack = 1` in `PackedGemmBlocking` (and `pack=1` in `gemm_tune_benchmark`) selects the scalar
  packers, so the two can be timed in the same process.

`gemm_pack_test` compares both packers against the scalar reference for every panel shape and for sizes
around the vector widths (strided sources too), and checks that 64 guard words after each destination are
never written. `gemm_pack_benchmark` times them alone:

| Block | scalar | AVX2 | Speedup |
|---|---|---|---|
| A 240 x 1024 | 25.4 GB/s | 76.9 GB/s | 3.0x |
| A 240 x 256 | 22.7 GB/s | 72.8 GB/s | 3.2x |
| A 24 x 1024 | 26.6 GB/s | 94.6 GB/s | 3.6x |
| B 1024 x 4080 | 6.4 GB/s | 14.4 GB/s | 2.3x |
| B 256 x 4080 | 22.6 GB/s | 31.6 GB/s | 1.4x |
| B 1024 x 256 | 18.9 GB/s | 30.4 GB/s | 1.6x |

`pack_a` reads 6 sequential streams, so it runs close to cache bandwidth. `pack_b` is much slower even
vectorized because of its access pattern: it takes one cache line from each of the kc matrix rows, a
stride of `ldb` floats (a large power of two for n = 2048, 4096), and uses each line once; the hardware
prefetcher does not follow strides that large and the page and cache-set mapping is poor. Software
prefetching 8, 16, 32 or 64 rows ahead was tried and gave no consistent gain (+12% on one block, -15% on
another), so it was removed. Reading several panels per row (so each source row is read contiguously) is
the remaining idea and was not tried.

End to end, scalar packing against AVX2 packing (same process, GFLOP/s relative to the AVX2 default):

| Threads | n = 256 | n = 1024 | n = 2048 |
|---|---|---|---|
| 1 | 0.94x | 0.99x | 0.95x |
| 4 | 0.94x | 0.99x | 0.95x |
| 12 | 0.97x | 0.96x | 0.98x |
| 24 | 0.97x | 0.98x | 0.97x |

So the vectorized packing is worth 1-6% overall (more where the product is small or the thread count is
low). Absolute results with it: 106 GFLOP/s on 1 thread at n = 1024 (95% of the 112 GFLOP/s core peak),
and 1083 GFLOP/s on 24 threads at n = 2048 (81% of the chip's 1333).

### 14. Multithreading: thread placement, pinning and how the loops are split

The threaded kernel was at 66-78% of the chip's measured peak. To see why, `PackedGemmBlocking::profile`
records, per call, how long each thread spent packing and in the micro-kernel, and `gemm_thread_benchmark`
prints it next to the GFLOP/s. For a warm 12-thread call at n = 2048 the average thread spent about 85% of
the wall time in the micro-kernel, 7% packing and 7% waiting at barriers: the structure was not the main
loss. The big loss turned out to be where the operating system put the threads.

**Thread placement.** On a CPU with SMT the OS sometimes runs two of our threads on the two halves of one
core and leaves another core idle. Compute-bound code on the shared core runs at half speed and every
barrier waits for it. It comes and goes between runs (it depends on what else is running), which made
every earlier threaded measurement noisy:

| Measurement | Not pinned | Each thread pinned to its own core |
|---|---|---|
| matmul n = 2048, 12 threads, GFLOP/s | 597 (a bad run) to 1050 | 973-1060, stable |
| matmul n = 4096, 12 threads | 638 (a bad run) | 1075 |
| matmul n = 1024, 2 threads | 107 (both threads on one core) | 192 |
| register-only FMA loop, 12 threads, time of a ~1 ms slice | 0.50 ms, up to 0.93 ms after 100 ms idle | 0.48 ms always |

MSVC's OpenMP (version 2.0) cannot pin threads, so `src/backends/cpu/affinity.hpp` does it: the CPU
topology comes from `GetLogicalProcessorInformationEx` (Linux: sysfs and `pthread_setaffinity_np`; compiled and tested
on the GitHub Actions Ubuntu runner, correctness only, no Linux timings), each thread restricts itself to the two hardware threads of its own physical core, and a team
fills the cores in order, performance cores first on hybrid CPUs. Details that matter:

- The calling thread is thread 0 of the team. It is pinned for the call and gets its old restriction back
  at the end, so the application's own thread is never left pinned. Leaving it unpinned instead made
  things worse (237 vs 297 GFLOP/s at n = 512, 4 threads), because it lands on a worker's core.
- Only one call pins at a time, never from inside another parallel region, and only for products of at
  least 8 million multiply-adds, so concurrent callers do not all pin to core 0 and tiny calls pay nothing.
- Settings: `PackedGemmBlocking::pin` is 0 (off), 1 (core), 2 (one hardware thread) or 3 (only a
  preference, the Windows "ideal processor"). Mode 3 did not help: it still produced the 2-thread
  collision (107 GFLOP/s) in the same test.
- `affinity_test` checks that pinning restricts the thread, thread numbers wrap around the cores, the
  logical mode leaves one hardware thread, mode 3 restricts nothing, and unpinning restores the original
  mask exactly.

**Which cores.** Threads are packed onto adjacent cores (one chiplet, one L3) before using the next.
Spreading them over both chiplets looked natural and was clearly worse, because the packed A and B panels
are shared and a cache line that has to cross between chiplets is slow (GFLOP/s, pinned, 2 / 4 / 6 threads):

| n | spread over both chiplets | adjacent cores |
|---|---|---|
| 256 | 126 / 192 / 200 | 161 / 242 / 290 |
| 512 | 169 / 300 / 410 | 190 / 343 / 497 |
| 1024 | 193 / 364 / 515 | 198 / 379 / 551 |
| 2048 | 197 / 380 / 555 | 200 / 389 / 568 |

**Ways of splitting the loops.** All four are in `matmul_f32_packed_parallel`, chosen with
`PackedGemmBlocking::parallel`, all tested for correctness:

| # | Strategy | Result (pinned, 12 threads, GFLOP/s at n = 512 / 1024 / 2048 / 4096) |
|---|---|---|
| 0 | Two parallel loops per K step: pack everything, then dynamically scheduled tiles of C (an MC-row block times a group of B panels) | 612 / 868 / 967 / 1083 |
| 1 | The same work in one parallel region for the whole call (the team is woken once) | 634 / 881 / 917 / 1085 |
| 2 | One region, B packed together, each thread packs its own rows of A (static split into rows x columns of threads, like BLIS) | 767 / 888 / 639 / 1087 |
| 3 | Strategy 0's dynamic tiles, but A packed privately per tile and kept while the thread stays on the same rows | 722 / 951 / 626 / 1091 |

- Waking the team once instead of twice per step (0 vs 1) makes no measurable difference.
- Packing A privately wins at n = 512 and 1024 (+18-25% and +2-10%) and is level at n = 4096, but at
  n = 1536-2560 it loses 40% whenever a call does not directly follow another one (the numbers above are
  the median of calls separated by a checksum; back to back the same strategies reach 1075-1110, the best
  of all). The penalty is about 10 ms per call, shows up in the micro-kernel time (24-28 ms instead of
  13.5), and I did not find the cause. Allocating the private buffers from one block instead of per thread
  changed nothing, a pure FMA loop does not show it, and pinning does not remove it. So strategies 2 and 3
  are kept as options but are not the default.
- **Default: strategy 1.** Same speed as 0, robust after idle time, and the threads pin themselves when the
  team starts, without an extra thread wake-up.

**Loop order and tile size.** Inside a block the micro-kernel can sweep A panels for each B panel (order 0)
or the other way round (order 1). A packed B panel is KC x 16 floats = 64 KB at KC = 1024, more than the
32 KB L1; an A panel is KC x 6 floats = 24 KB and fits, so the A panel should stay in L1 while B streams
past (order 1; the default is derived from the L1 size). Strategy 0, pinned, 12 threads, GFLOP/s:

| Tiles per thread | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| n = 2048, order 0 | 956 | 975 | 959 | 1014 |
| n = 2048, order 1 | 618 | 707 | 1056 | 1052 |
| n = 4096, order 0 | 974 | 1070 | 1092 | 1105 |
| n = 4096, order 1 | 992 | 1065 | 1092 | 1090 |

Order 1 is 4-7% faster at n = 2048 and 25% faster for a call after idle time, but only with 16 or more
tiles per thread (with 4 or 8 it collapses, probably because the last tiles are too coarse). The default is
16 tiles per thread.

**One thread per physical core for small products.** The second hardware thread of a core adds no FMA
throughput; for small products it only adds barrier and packing overhead (n = 256: 266 GFLOP/s on 12
threads, 185 on 24). Products below 2^30 multiply-adds (about n = 1024) now use at most one thread per
core; larger ones use all hardware threads, which gains a few percent (n = 4096: 1144 on 24 threads against
1058 on 12).

**Defaults after this work (Ryzen 9 5900X):** strategy 1, loop order 1, 16 tiles per thread, pinning on
when the topology is known, MC = 240, KC = 1024, NC = 8160.

**Caveats.** All numbers are single runs on one busy desktop (antivirus and other background programs were
running), so differences below about 5% are not meaningful. The Linux pinning code passes its tests on the GitHub Ubuntu runner but has no timings, and pinning on the
i7 laptop has not been run. The cause of the private-A penalty after idle time is open.

### 15. Strides: no copies for transposed, sliced or padded operands

`matmul` used to turn every non-contiguous input into a contiguous copy before calling the kernel
(`a.contiguous()` in `src/ops/blas.cpp`), and that copy is a single-threaded strided read. The backward
pass is made of such inputs: `grad_a = grad x b^T` and `grad_b = a^T x grad`, where `grad` is often a
broadcast view with stride 0; `gemm` with transposes goes through the same path. At n = 2048 the copy of
one transposed matrix takes about as long as the multiplication itself.

The packing step already reads every element of A and B once, so it can read them in place. Everything
below takes strides: element (i, p) of A is `a[i * rsa + p * csa]`, element (p, j) of B is
`b[p * rsb + j * csb]`, and C has a row stride `ldc`.

| Operand layout | Packing path |
|---|---|
| A row-major, any leading dimension (`csa = 1`) | the 8 x 8 register transpose of section 13 |
| A transposed (`rsa = 1`) | direct 6-float copy per depth step, no transpose; depth steps outermost so each source column is read as one run |
| B row-major, any leading dimension (`csb = 1`) | 256-bit copies of section 13 |
| B transposed (`rsb = 1`) | 8 x 8 register transposes, 8 depth steps at a time |
| anything else (odd strides, stride 0) | generic scalar loops |

- The new entry points are `matmul_f32_packed_strided` and `matmul_f32_packed_parallel_strided`; the old
  contiguous ones call them with `(k, 1)`, `(n, 1)` and `ldc = n`.
- `src/ops/blas.cpp` no longer makes inputs contiguous when the tensors are on the CPU; the CPU backend
  reads `Tensor::strides()` and passes them on. Other devices still get contiguous copies.
- On a CPU without AVX2 the strided entry points copy the operands into contiguous temporaries and use the
  plain loops, so every CPU stays correct.

**Result** (public API, GFLOP/s, all threads; "copy" is the old behaviour, `contiguous()` then `matmul`):

| n | operands | copy first | in place | speedup |
|---|---|---|---|---|
| 512 | A B | 384 | 410 | 1.07x |
| 512 | A^T B | 102 | 386 | 3.80x |
| 512 | A B^T | 111 | 409 | 3.68x |
| 512 | A^T B^T | 63 | 416 | 6.61x |
| 1024 | A^T B | 217 | 766 | 3.52x |
| 1024 | A B^T | 222 | 765 | 3.44x |
| 1024 | A^T B^T | 118 | 762 | 6.49x |
| 2048 | A B | 921 | 919 | 1.00x |
| 2048 | A^T B | 364 | 920 | 2.53x |
| 2048 | A B^T | 360 | 905 | 2.51x |
| 2048 | A^T B^T | 226 | 904 | 4.00x |

With one operand transposed the product is 2.5-3.8x faster, with both 4.0-6.6x (the backward pass). In
place, a transposed product runs at the speed of a contiguous one (n = 2048: 919, 905 and 904 against
919): the transposed packers cost nothing measurable. Contiguous products are unchanged.

**Does the row stride matter?** A leading dimension that is a large power of two (n = 2048 floats =
8 KB) makes the rows of a block map to the same cache sets, which is a known problem for strided code.
Kernel-level sweep, row strides n, n + 16 and n + 1 for A, B and C (GFLOP/s):

| n | ld = n | ld = n + 16 | ld = n + 1 |
|---|---|---|---|
| 512 | 622 | 626 | 628 |
| 1024 | 945 | 942 | 940 |
| 2048 | 1093 | 1090 | 1070 |

Within 1-2%. The packing step absorbs the stride (every source row is read as a contiguous run and
written to a panel), so there is nothing to gain from padding the matrices.

**Tile layout.** The layouts were already contiguous where it matters: an A panel is `kc x 6` floats
(24 KB at KC = 1024) and a B panel `kc x 16` (64 KB), each read front to back by the micro-kernel, and
the panels sit one after the other. The sweep above shows no sensitivity to strides, the earlier sweeps
(sections 7, 11, 14) cover the tile shape, the block sizes and the loop order inside a block, and the
register-level analysis (section 12) shows the kernel at 90-95% of the FMA peak. I did not try padding
the stride between packed panels; nothing measured points to a gain from it.

**Tests.** `gemm_pack_test` compares every packer with the scalar reference for the row-major, padded,
transposed and odd-stride layouts (guard words after each panel). `gemm_packed_test` runs 5 layouts for A
times 5 for B (row-major, padded, transposed, transposed and padded, interleaved) on 8 shapes with both
kernels and default and tiny block sizes, writes C with a larger row stride, and checks the unused
columns and the memory after C are untouched; four large products also cover the pinned path.
`matmul_test` multiplies large transposed, sliced and transposed-and-sliced views through the public API
and checks the gradient of `sum(a x b)` exactly (the backward pass with the stride-0 gradient).

**Not covered.** The GPU backends still receive contiguous copies. `gemm` applies alpha and beta as
separate elementwise passes after the product (fusing them into the kernel is on the open list, probably to be done another time). `contiguous()` itself is still single-threaded for the
operations that need it.

### 16. Packing overlapped with compute (strategy 4) and KC = 768

The profile of strategy 1 (`gemm_thread_benchmark`, `profile` on) at n = 4096 showed where the last
14% goes: each thread spent about 5% of the call packing and 4-7% waiting at barriers. Packing is slow
under threads: 12 threads together packed at about 1.7 GB/s each, against 77 (A) and 14-30 (B) GB/s for
one thread alone, because every thread packs at the same moment and they share the DRAM bandwidth.
The micro-kernel, meanwhile, hardly touches memory. So the two should run at the same time.

**Strategy 4** (`PackedGemmBlocking::parallel = 4`, the new default) keeps two copies of the packed A and B.
Per (jc, pc) step there is one work list: the tiles of this step, with the pack items of the next step
spread evenly among them (item t is a pack item when `floor((t+1) P / N) > floor(t P / N)`), handed out
dynamically, the packs writing into the other buffer. Only the first step is packed on its own. One
barrier per step remains (the buffer of step s is repacked only during step s + 2). Cost: twice the
packing memory (at n = 4096 and KC = 768, 2 x 24 MB).

Each strategy measured in its own process (strategies in one process share the scratch buffers, and the
buffer size turned out to matter, see below), GFLOP/s, median / back to back / after 5 ms idle:

| n | threads | strategy 1, KC 1024 (old default) | strategy 4, KC 1024 | strategy 4, KC 768 (new default) |
|---|---|---|---|---|
| 1536 | 12 | 1013 / 1013 / 673 | 1032 / 1054 / 993 | 1067 / 1069 / 1055 |
| 2048 | 12 | 1056 / 1059 / 1053 | 695 / 1056 / 679 | 1084 / 1077 / 1057 |
| 2560 | 12 | 1066 / 1067 / 1011 | 963 / 1106 / 927 | 960 / 1100 / 820 |
| 3072 | 12 | 950 / 1080 / 864 | 1015 / 1135 / 939 | 986 / 1108 / 928 |
| 4096 | 12 | 1092 / 1111 / 1046 | 1161 / 1168 / 1090 | 1141 / 1133 / 1135 |
| 1536 | 24 | 1031 / 1048 / 999 | 935 / 1101 / 830 | 1089 / 1100 / 1084 |
| 2048 | 24 | 1080 / 1104 / 816 | 849 / 1105 / 664 | 1134 / 1119 / 1130 |
| 2560 | 24 | 1077 / 1096 / 860 | 891 / 1128 / 885 | 1101 / 1147 / 834 |
| 3072 | 24 | 983 / 1152 / 913 | 1052 / 1191 / 971 | 1042 / 1181 / 964 |
| 4096 | 24 | 1151 / 1165 / 1113 | 1213 / 1228 / 1152 | 1204 / 1213 / 1200 |

(One of two repeats shown; the second agreed within a few percent except where noted below.) On 6
threads, one chiplet, strategy 4 is 2-5% ahead of strategy 1 at every size from 512 to 4096 in all three
modes. Barrier wait dropped from 4-7% to 1.4-3% of the call.

**Why KC = 768.** With KC = 1024, strategy 4 has a large slowdown at exactly n = 2048 in the median and
after-idle modes (about 680 instead of 1060 GFLOP/s), while back to back it is fine. The same slowdown
appears for strategy 1 when its buffers are made as large (KC = 1536 or 2048, or after strategy 4 grew the
shared buffers in the same process), so it depends on how much packed memory is in use, not on the
overlap. A KC sweep at n = 2048 (12 threads): strategy 4 is clean at KC 512 and 768 and slow at 256,
384 and 1024; strategy 1 is clean at 512-1024 and slow at 256 and 1536. KC = 768 is clean at 2048 and
within 0-2% of KC 1024 elsewhere back to back. Single-thread speed does not change (105.6-105.9 GFLOP/s).

**The slowdown after idle time, what is known.** It is the same effect as the "10 ms penalty" of strategies
2 and 3 (section 14). Facts gathered this time: it only appears in calls that follow other work or idle
time, never back to back; it shows as extra micro-kernel time (about 8-12 ms per thread at n = 2048-4096),
not packing time; it **never appears on 6 threads** (one chiplet) at any size; it depends on the size of the
packing buffers; at n = 2560 and 3072 it still hits every strategy now and then (strategy 4, KC 768, 12
threads, n = 2560: median 960 and 822 in two repeats, against 1100 back to back). A first guess, that the
cross-chiplet traffic on shared packed panels causes it, was tested with strategy 5 (no panel is shared
across chiplets) and is wrong: strategy 5 shows it as well. Clock ramp-up was already excluded (section
14). Still untested: power states of the Infinity Fabric and memory controller after idle (BIOS settings
"DF C-states" / "APBDIS"), which would fit "only with both chiplets and only after idle".

### 17. Splitting the team by chiplet (strategy 5)

Section 14 found that putting threads on adjacent cores (one chiplet) before spreading them is up to 45%
faster for small products, because the packed panels are shared and a cache line that crosses chiplets is
slow. With 12 or 24 threads both chiplets are in use, so the same loss returns. Strategy 5 splits the team
by L3 cache: `core_cache_domain()` (new in `affinity.hpp`, from `GetLogicalProcessorInformationEx(
RelationCache)` on Windows and `cache/index3/id` on Linux; `affinity_test` checks it) gives each pinned
thread its chiplet. Each group computes the columns of C in proportion to its thread count, packs the B
panels of those columns and its **own copy of A**, and takes work only from its own lists (if the runtime
ever gives fewer threads than asked, every thread works through every list, so the result stays correct).
It runs on the double-buffered scheme of strategy 4.

Strategy 4 against 5, 12 threads, two separate processes each, median / back to back / after idle:

| n | strategy 4 | strategy 5 | |
|---|---|---|---|
| 256 | 277 / 274 / 212 | 309 / 307 / 209 | +11% |
| 384 | 499 / 493 / 430 | 618 / 613 / 452 | +24% |
| 512 | 678 / 677 / 574 | 812 / 810 / 641 | +20% |
| 768 | 869 / 866 / 728 | 1025 / 1024 / 560 | +18% (worse after idle) |
| 1024 | 918 / 916 / 904 | 801 / 1054 / 574, 628 / 885 / 529 | erratic |
| 4096 | 1161 / 1169 / 1083 | 1137 / 1168 / 1102 | equal; A is packed twice |

So the default strategy 4 splits by chiplet below 2^29 multiply-adds (about n = 810, `max_macs_for_groups`)
and shares above. Strategy 5 forces the split at every size.

### 18. Packing several B panels per pass

Section 13 left one idea for `pack_b`: one panel at a time reads a single 64-byte line from each of the kc
rows, with a stride the hardware prefetcher does not follow. `pack_b_panels_avx2` copies `run` panels per
pass over the rows (two rows per iteration), so each row is read as a run of `run` lines; the threaded
driver's B work items are runs of 4 panels. `gemm_pack_benchmark`, one thread, GB/s:

| Block (ld) | 1 panel per pass | 2 | 4 (default) | 8 |
|---|---|---|---|---|
| B 1024 x 4096 (4096) | 17.8 | 23.4 | 34.0 | 37.0 |
| B 1024 x 4080 (8192) | 17.1 | 24.2 | 26.4 | 32.4 |
| B 1024 x 2048 (2048) | 28.5 | 40.7 | 45.5 | 45.7 |
| B 256 x 4080 (8192) | 32.9 | 48.6 | 52.5 | 48.2 |
| B 1024 x 256 (2048) | 27.1 | 43.7 | 46.2 | 45.9 |

1.5-1.9x faster on its own. In the threaded matmul it changes nothing measurable (pack time at n = 4096,
12 threads, stayed at 5.4-5.8 ms per thread): with all cores packing at once the limit is DRAM bandwidth,
and strategy 4 already hides packing behind the arithmetic. Kept, since it costs nothing and helps one
thread. `gemm_pack_test` checks runs of 1, 2, 3, 4 and 8 panels against the scalar reference.

### 19. Measured and not adopted

| Approach | Result |
|---|---|
| Tiles per thread 8 / 16 / 24 / 32 with strategy 4 (n = 1536-4096, 12 and 24 threads) | 16 best or tied everywhere; 8 collapses in the median mode at 1536-2048; unchanged |
| Masked edge tiles for sizes that are not multiples of 6 x 16 | Not written: the current scratch-tile edges cost at most 2% (12 threads: n = 1000 931, 1024 918, 1025 899, 2047 1076, 2048 1076, 2050 1071; 1 thread: all within 2%) |
| Strategy 5 at every size | Erratic at n = 1024, equal at 4096 (A is packed twice); used only for small products |

Also fixed: strategy 3 wrote C with row stride n instead of `ldc` (wrong results for a padded C with that
non-default strategy). `gemm_packed_test` now runs the large strided case with every strategy.

### 20. Manual unrolling, register use and where the broadcasts go

Section 12 found the old unrolled kernel (shape 1) spilling and 25% slower, without knowing why. This round
wrote the variants again, read the generated code of each (`dumpbin /disasm` of `gemm_packed.obj`) and
measured the micro-kernel on its own with a new tool, `gemm_kernel_benchmark` (one pinned thread, packed
panels already in cache, no packing, the variants alternating over 9 rounds).

**The baseline loop** (shape 0), per depth step: `vmovups ymm1/ymm2` (the B row), then six times
`vbroadcastss ymm0, [rdx+4r]` followed by its two `vfmadd231ps`, then 2 `lea`, `sub`, `jne`: 23
instructions, 15 of the 16 ymm registers (accumulators ymm3-ymm14), no stack traffic. A step needs 6 cycles
on the two FMA pipes and issues in about 4, so it is FMA bound.

**Variants** (`PackedGemmBlocking::shape`, all tested by `gemm_packed_test`):

| shape | Variant | What the assembly shows |
|---|---|---|
| 4, 5 | Unrolled x2 / x4, the three temporaries (`b0`, `b1`, `a`) declared once and reused | MSVC hoists the B loads and broadcasts of *all* unrolled steps to the top of the body (e.g. 4 B vectors and 6 broadcasts live at once), runs out of registers and keeps 5-7 accumulators on the stack: 28-31 ymm loads/stores to `[rbp+...]` inside the loop |
| 6 | Broadcasts pipelined one row ahead: the 16th register holds the next row's A value while the current row's FMAs run (`x0`/`x1` alternate; the last step of a panel is peeled so nothing past the panel is read) | Exactly as written, 16 registers, no spills |
| 7 | Pipelined, unrolled x2, no fence | Hoisting again: 22 spill moves |
| 8, 9 | Unrolled x2 / x4 with a **compiler fence** between steps (`_ReadWriteBarrier()` on MSVC, an empty `asm volatile` memory clobber elsewhere: no instruction, but no load moves across it) | No spills; constant displacements (`[r8+40h]`, `[rdx+1Ch]`...), one pointer update and one branch per 2 / 4 steps |
| 10, 11 | Pipelined, unrolled x2 / x4, fenced | No spills; ymm0/ymm1 alternate as broadcast registers, ymm2/3 hold B, ymm4-15 accumulate: all 16 in use |

**Kernel alone** (GFLOP/s, median of 9; % of the measured 112 GFLOP/s core peak):

| Kernel | L1: kc 256, 1 B panel | L2: kc 768, 8 B panels (the real loop order) |
|---|---|---|
| 6x16 baseline (shape 0) | 109.1 (97.4%) | 109.4 (97.7%) |
| unrolled x2, fenced (8) | 109.0 (97.3%) | 109.7 (98.0%) |
| unrolled x4, fenced (9) | 108.5 (96.9%) | 109.7 (97.9%) |
| pipelined (6) | 107.7 (96.1%) | 108.0 (96.4%) |
| pipelined x2, fenced (10) | 108.4 (96.7%) | 108.7 (97.0%) |
| pipelined x4, fenced (11) | 107.2 (95.7%) | 108.6 (97.0%) |
| 4x24 (2) | 108.7 (97.1%) | 106.4 (95.0%) |
| 12x8 (3) | 99.3 (88.6%) | 97.2 (86.8%) |
| old unrolled x4 (1) | 82.5 (73.7%) | 83.2 (74.3%) |
| unrolled x2 / x4, no fence (4, 5) | 71.5 / 82.9 | 72.1 / 83.5 |
| pipelined x2, no fence (7) | 70.9 (63.3%) | 70.6 (63.1%) |

End to end (`gemm_tune_benchmark shape=0,8,9,10,11`, interleaved re-timing), 1 thread: shape 0 best or tied
at n = 512, 1024, 2048 and 4096; fenced unrolling 0-2% behind, pipelined x4 always last (1-5% behind). 12
and 24 threads: all within noise of shape 0 at every size. (The threaded part of that first run was affected
by a bug in `gemm_tune_benchmark`, see section 21; rerun with the fix, prefetch off for all, GFLOP/s:
n = 1024 / 2048 / 4096 on 12 threads, shape 0: 918 / 1084 / 1147, shapes 8-10: 921-923 / 1065-1071 /
1137-1141; on 24 threads shape 0: 958 / 1123 / 1204, shapes 8-10: 932-953 / 1119-1133 / 1185-1195. The
conclusion is the same.)

Findings:

- **The kernel itself is finished.** At 97.7% of the FMA peak there are about 2.5 points left, and they
  are the per-call costs (zeroing 12 accumulators, saving xmm6-xmm15 for the Windows ABI, the C update),
  which unrolling does not touch. Single-thread matmul sits at 94-95%; the difference to the kernel's 97.7%
  is packing and the C traffic, not the loop body.
- **Unrolling helps only if the compiler can be kept from spilling, and then it changes nothing.** The
  loop overhead it removes (2 `lea`, `sub`, `jne` per step) already issues in the spare front-end slots of an
  FMA-bound loop. Without the fence MSVC's scheduler turns every unrolled version into a spilling one, which
  explains the 25% loss of section 11.
- **Where the broadcast goes does not matter on Zen 3.** Broadcasting right before the two FMAs that use it
  (baseline) is as fast as broadcasting a row ahead into a second register; the out-of-order core already
  hides the broadcast's load latency, and the pipelined form costs about 1% (one more instruction
  dependency chain through the alternating registers and the peeled last step).
- The default stays shape 0. The variants remain selectable for other CPUs (a core with fewer rename
  registers or a smaller scheduler might prefer the pipelined form), and `gemm_kernel_benchmark` measures
  them on any machine in a few seconds.

### 21. Prefetching, second round

Section 7 tried two software prefetches (the C tile, and A/B 8 steps ahead) and found nothing. Since then the
picture has changed: the kernel alone runs at 97.7% of peak (section 20) but end to end it is 94-95% on one
thread and lower with 12-24 threads, so the losses are in memory traffic around the kernel. This round tried
prefetching at each place that touches memory.

**A benchmark bug, fixed first.** `gemm_tune_benchmark` built each swept variant from a blank
`PackedGemmBlocking{}` instead of the current defaults, so the variants ran with strategy 0, no pinning and
loop order 0, while the "default" row it compares them with used the real defaults. Single-thread sweeps
were barely affected; threaded variants looked 6-34% slower than the default (seen in section 20's first
run). Variants now start from the defaults and change only the swept settings. Earlier sections' block-size
sweeps (section 7) ran before strategy 1 and pinning existed, when the blank configuration *was* the
default, so they are not affected.

**The modes** (`PackedGemmBlocking::prefetch` inside the 6x16 kernel, `prefetch_block` between tiles in
`compute_block`; `gemm_packed_test` runs all 35 combinations in both loop orders):

| Setting | What is prefetched |
|---|---|
| prefetch 1 / 2 | The C tile (T0) before the loop / also A and B 8 steps ahead (section 7) |
| prefetch 3 | B 32 steps (2 KB) ahead into L1 |
| prefetch 4 | B 128 steps (8 KB) ahead into L2 (for B panels that stream from L3 under threads) |
| prefetch 5 | The C tile with **write intent** (`PREFETCHW`) before the depth loop |
| prefetch 6 | 5 and 3 together |
| prefetch_block 1 / 2 | The *next* tile's C, before computing this one (T0 / write intent) |
| prefetch_block 3 | The next A panel (18 KB at KC = 768), spread over the tiles of the current row into L2, as BLIS does |
| prefetch_block 4 | 2 and 3 together |
| `pack_b(..., ahead)` | In the B packer, the source rows `ahead` rows down (runs of 4 lines per row) |

**Results.** Kernel modes, one sweep (GFLOP/s relative to no prefetch): on 1 thread every mode is within
0.4% at n = 1024-4096. On 12 and 24 threads, modes 5 and 6 are first or second in all six size/thread
cells (+1-2%); B prefetch alone (3, 4) and the old mode 2 are level. Between-tile modes: the next-A-panel
prefetch (3, 4) gains nothing on 1 thread and twice fell into the after-idle slowdown (0.58x and 0.80x at
n = 2048), plausibly by pushing 18 KB per row of extra lines into L2; dropped.

Deciding between write-intent prefetch of the current tile (prefetch 5), of the next tile (prefetch_block 2)
and both, two repeats at n = 256-4096 on 1, 6, 12 and 24 threads; prefetch 5 against no prefetch:

| Threads | n = 256-512 | n = 1024 | n = 2048-4096 |
|---|---|---|---|
| 1 | +0.1 to +0.6% | -0.0 / +0.2% | +0.1 to +0.5% |
| 6 | -0.6 to +0.9% | +1.2 / +1.5% | +0.1 to +0.5% |
| 12 | -1.0 to +0.0% | +3.5 / +3.4% | +0.2 to +1.2% |
| 24 | -0.6 to -0.1% | +0.9 / +2.3% | -0.7 to +0.3% |

prefetch_block 2 costs 1-4% at n = 256-512 (the extra loop and prefetches per tile) and is mixed above; both
together are below prefetch 5 alone. **prefetch 5 is the new default.** Why it helps: the C update after the
depth loop (load, add, store 6 rows) cannot start until the loop is retired, so a C line that is not in L1
stalls the end of every tile; with threads the line was often last written by another core (the previous K
step's tile), and a plain load then a store needs two transactions to get it exclusive. One `PREFETCHW` per
line at the start of the tile, about 1.3 us before the update, brings it in owned. Why plain T0 prefetch of
C (mode 1) did not do the same in section 7: it brings the line shared, so the store still has to upgrade
it, and at that time pinning was off and the noise was larger than the effect.

The B packer with software prefetch (`gemm_pack_benchmark`, run 4, GB/s): `ahead` = 2 rows is +3-7% on
every B block (B 1024 x 4096: 34.8 -> 37.2; B 1024 x 2048: 44.9 -> 47.2), 4 mixed, 8-32 slower (down to
-10%, the prefetches crowd the miss buffers). Packing B is about 3% of a single-thread call and DRAM-bound
with threads, so +5% of it is under 0.2% end to end: left as an option, off.

**End to end with the new default** (`matmul_openblas_benchmark`, packed GFLOP/s, before -> after): n = 1024
on 12 / 24 threads 914 -> 942 / 951 -> 974; n = 2048 on 24 threads 1136 -> 1141; n = 4096 on 12 / 24
threads 1139 -> 1161 / 1202 -> 1213; one thread unchanged (106).

### 22. Our own thread pool

**Why.** MSVC's OpenMP (version 2.0) gives no control over what idle threads do: after a parallel
region they spin for a while and then sleep, and waking them costs tens of microseconds. A 512 x 512
product takes 280 microseconds on 12 threads, so the wake-up and the barriers were a visible part of it
(26.9% of the wall time was not packing or arithmetic), and calls after idle time were slower still.

**What.** `src/backends/cpu/thread_pool.hpp/.cpp`, used by strategies 4 and 5 when
`PackedGemmBlocking::pool` is 1 (now the default):

- Workers are started on demand and never exit. Worker w is always thread w of the team, so its
  pinning and its packing buffer stay valid from call to call.
- A job is published as one atomic word (a counter and the team size). The caller runs as thread 0.
- After a job, a worker that was in the team spins for 2 ms (`set_pool_spin_us`) and then sleeps on
  its own mutex and condition variable. The caller wakes exactly the sleeping members of the next
  team.
- A worker that was not in the last team sleeps at once. Before this, workers 12-23 kept spinning
  during 12-thread products on the second hardware thread of the working cores, and now and then a
  whole measurement ran 2x to 7x slower (869 against 107 GFLOP/s for the same product). After the
  change that did not happen again in three runs of the 21 shapes.
- The barrier spins (with a yield every 4096 pauses).
- One team at a time: a call from inside a team, or while another thread's team is running, is
  refused and runs in an OpenMP region as before.

**A bug found on the way.** The first version let a new worker read the job word itself when it
started. A worker that started only after the first job was published then waited for a second one,
and the caller waited for it forever. The job word is now read before the thread is created and
passed in. (`thread_pool_test` covers growing, shrinking and oversubscribed teams, 2000 short calls,
sleeping workers, nested and concurrent callers.)

**Measured** (`gemm_thread_benchmark ... pool=0,1`, 12 threads, strategy 4, GFLOP/s):

| n | call pattern | OpenMP region | pool |
|---|---|---|---|
| 512 | median | 802 | 940 (+17%) |
| 512 | after 5 ms idle | 608 | 646 (+6%) |
| 512 | time not in pack or kernel | 26.9% | 14.3% |
| 1024 | median | 943 | 971 (+3%) |
| 1024 | after 5 ms idle | 637 | 852 (+34%) |
| 1024 | time not in pack or kernel | 6.6% | 4.1% |

On the network shapes of section 23 (best thread count, before any other change): mlp 784->512 at
batch 16 105 -> 155, batch 64 329 -> 663, batch 256 649 -> 894; transformer 768->768 with 128 tokens
694 -> 925; attention scores 128x128, depth 64: 90 -> 126; weight gradient 768x3072, batch 64:
447 -> 827.

### 23. The shapes a neural network multiplies, and private B packing

**The benchmark.** `gemm_shapes_openblas_benchmark` times 21 products against OpenBLAS at the same
thread counts, alternating, medians over 3 rounds: dense layers at batch 1 to 256, transformer
projections (768->768, 768->3072, 3072->768 for 128 to 8192 tokens), attention scores, a 32000-wide
logits layer, convolutions as im2col, and weight gradients (A transposed, depth = batch). "best"
compares each library at its own best thread count.

**First result** (pool on, nothing else changed): ahead on 18 of 21, geometric mean 1.55x, but three
shapes with few rows and a large weight matrix lost clearly:

| shape (m x n x k) | ours | OpenBLAS | ratio |
|---|---|---|---|
| mlp 4096->4096, batch 32 (32 x 4096 x 4096) | 174 | 401 | 0.43x |
| logits, batch 64 (64 x 32000 x 768) | 256 | 369 | 0.69x |
| mlp 4096->4096, batch 256 (256 x 4096 x 4096) | 817 | 957 | 0.85x |

**Why.** The Goto scheme packs a KC x NC block of B (768 x 4096 floats = 12.6 MB) into a shared
buffer and then multiplies every row of A with it. With thousands of rows that copy is amortized. With
32 rows there are only 32 multiply-adds per packed element: all of B (64 MB) is read from memory,
written to a buffer too large for L2, and read back. On 12 threads that was 6.2 ms per call, of which
the arithmetic needs under 1 ms: the call waits for memory (about 190 MB of traffic at 31 GB/s).
Smaller KC did not help (173 -> 204 at best). OpenBLAS, which sees the product column-major, packs
this operand in L2-sized blocks and so only reads it.

**What.** `PackedGemmBlocking::private_b` (default 2 = by shape). In strategies 4 and 5 there is then
no shared packed B. A work item is a run of B panels (as many as fit in half the L2: 5 panels of
16 columns at KC = 768): the thread packs them into its own buffer and multiplies them with all the
rows of the shared packed A straight away. The buffer stays in L2 and is reused for the next item, so
B is only read. A is still packed once per depth step and shared, overlapped with the previous step as
before. The single-thread kernel has the same path. Used when m <= 512 and either the rows fit one
MC block or there are at least 4 B panels per thread (with fewer, the work cannot be balanced:
512 x 256 x 2304 was 859 shared, 724 private).

The packer reads one row of B per pass over the run of panels; the rows are n floats apart, which
the hardware prefetcher does not follow, so it prefetches 8 rows ahead (`private_b_pack_ahead`):

| prefetch distance (rows) | 0 | 2 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|---|
| 32 x 4096 x 4096, 12 threads, GFLOP/s | 368 | 396 | 418 | 419 | 435 | 437 |
| 64 x 32000 x 768 | 584 | 586 | 611 | 611 | 624 | 613 |

**Measured** (12 threads unless noted, GFLOP/s, shared -> private):

| shape (m x n x k) | shared | private | OpenBLAS best |
|---|---|---|---|
| 32 x 4096 x 4096 | 173 | 430 | 389 |
| 64 x 32000 x 768 | 255 | 629 | 361 |
| 256 x 4096 x 4096 (24 threads) | 811 | 992 | 928 |
| 512 x 3072 x 768 | 954 | 1126 | 901 |
| 128 x 2048 x 2048 | 761 | 906 | 709 |
| 16 x 512 x 784 | 154 | 372 | 78 |
| 64 x 32000 x 768, one thread | 64 | 86 | 73 |

Above 512 rows the two are within 5% of each other in both directions, so the shared buffer (tested
longest on square matrices) stays there. The 32-row product is now limited by reading B once
(64 MB in 2.5 ms); OpenBLAS is at the same limit.

### 24. One row, and smaller products pinned

**One row (batch 1).** A network evaluated on a single sample multiplies a 1 x k row by the weights.
The 6x16 kernel fills one of its six rows and copies all of B first: 8 GFLOP/s. `row_times_matrix`
reads B in place, four rows per pass, into a block of C that stays in L1, adding the products in
increasing depth like the kernel does; with several threads each takes its own run of columns.

| shape | before | after | OpenBLAS |
|---|---|---|---|
| 1 x 512 x 784 | 8 | 38 | 3 |
| 1 x 768 x 768 | - | 38 | 5 |
| 1 x 4096 x 4096, 12 threads | - | 44 | 17 |
| 1 x 32000 x 768, 12 threads | - | 37 | 15 |

**Pinning from 4M multiply-adds** (was 8M). Below the limit the team is not pinned and so not split by
chiplet. 784 x 512 x 16 (6.4M multiply-adds, a weight gradient at batch 16) ran at 336 GFLOP/s on 6
threads and 124 on 12; pinned and split it reaches 271 on 12. At 1M the pinning calls themselves cost
too much (128 x 128 x 64: 149 -> 113), so the limit is in between.

**Result on the 21 shapes** (`gemm_shapes_openblas_benchmark`, defaults, GFLOP/s, each library at its
best of 1, 12 and 24 threads):

| shape | m | n | k | ours | OpenBLAS | ratio |
|---|---|---|---|---|---|---|
| mlp 784->512, batch 1 | 1 | 512 | 784 | 38 | 3 | 12.29x |
| mlp 784->512, batch 16 | 16 | 512 | 784 | 365 | 78 | 4.68x |
| mlp 784->512, batch 64 | 64 | 512 | 784 | 681 | 230 | 2.95x |
| mlp 784->512, batch 256 | 256 | 512 | 784 | 900 | 591 | 1.52x |
| mlp 512->10, batch 64 | 64 | 10 | 512 | 38 | 32 | 1.19x |
| mlp 4096->4096, batch 32 | 32 | 4096 | 4096 | 430 | 389 | 1.10x |
| mlp 4096->4096, batch 256 | 256 | 4096 | 4096 | 992 | 928 | 1.07x |
| transformer 768->768, 128 tokens | 128 | 768 | 768 | 992 | 450 | 2.20x |
| transformer 768->768, 2048 tokens | 2048 | 768 | 768 | 1024 | 608 | 1.68x |
| transformer 768->3072, 512 tokens | 512 | 3072 | 768 | 1164 | 901 | 1.29x |
| transformer 3072->768, 512 tokens | 512 | 768 | 3072 | 1046 | 934 | 1.12x |
| transformer 768->3072, 8192 tokens | 8192 | 3072 | 768 | 1156 | 952 | 1.21x |
| attention scores 128x128, depth 64 | 128 | 128 | 64 | 145 | 65 | 2.21x |
| logits 768->32000, batch 64 | 64 | 32000 | 768 | 629 | 361 | 1.74x |
| conv im2col 3136 px, 576->64 | 3136 | 64 | 576 | 832 | 459 | 1.81x |
| conv im2col 784 px, 1152->128 | 784 | 128 | 1152 | 895 | 534 | 1.67x |
| conv im2col 196 px, 2304->256 | 196 | 256 | 2304 | 702 | 499 | 1.41x |
| conv im2col 12544 px, 147->64 | 12544 | 64 | 147 | 732 | 602 | 1.22x |
| weight grad 768x3072, batch 64 | 768 | 3072 | 64 | 909 | 326 | 2.79x |
| weight grad 4096x4096, batch 256 | 4096 | 4096 | 256 | 872 | 754 | 1.16x |
| weight grad 784x512, batch 16 | 784 | 512 | 16 | 271 | 70 | 3.88x |

Ahead on 21 of 21, geometric mean 1.88x (1.55x with the pool alone, 18 of 21). On one thread we are
ahead on all 21 as well (1.04x to 1.73x, 12x at batch 1). One same-thread-count cell is behind:
256 x 4096 x 4096 on 12 threads, 866 against 928 (0.93x); on 24 threads it is 992 against 901.

### 25. Balance: column blocks, static tiles, finer rows, more threads for small products

A second pass over the network shapes and the first run at n = 8192. The common theme is balance:
who gets which piece of the work, and how large the pieces are.

**Column blocks of equal size (n = 8192).** The first run at n = 8192 was behind OpenBLAS on one
thread, 87 against 105 GFLOP/s (0.83x), and on 2 and 24 threads. NC is 8160, so the columns were
split into 8160 + 32, and for the last 32 columns all of A was packed a second time. `balanced_nc`
splits n into the fewest blocks of at most NC columns, all the same size (4096 + 4096):

| n = 8192, threads | 1 | 2 | 4 | 8 | 12 | 16 | 24 |
|---|---|---|---|---|---|---|---|
| before, GFLOP/s | 87 | 176 | 413 | 809 | 1171 | 1173 | 1145 |
| after | 106 | 209 | 420 | 821 | 1189 | 1197 | 1146 |
| OpenBLAS | 105 | 207 | 410 | 804 | 979 | 875 | 1179 |

**Static tiles** (`PackedGemmBlocking::static_items`, default 1). Work items were handed out first
come, first served from one counter, so which thread computed which columns changed from call to
call, and with it which core's cache held those columns of B and C. Now each thread owns a fixed run
of a list's items and takes from the other threads of its chiplet only when its own run is done.
The same thread reads the same columns of the weights on every call. The first packing pass
(list 0) stays first come, first served: with a fixed run of A panels to pack, 3136 x 64 x 576 was a
third slower (packing 0.26-0.45 ms per thread instead of 0.08-0.25), with no gain anywhere else.

| shape, 12 threads, GFLOP/s | first come | static |
|---|---|---|
| 32 x 4096 x 4096 | 399-434 | 456-540 |
| weight grad 4096 x 4096, batch 256 | 854-895 | 1062-1087 |
| weight grad 784 x 512, batch 16 | 264-282 | 476-486 |
| n = 1024 | 933-976 | 1024-1052 |
| n = 2048, 24 threads | 1104 | 1158 |
| 2048 x 768 x 768 | 982-1027 | 1026-1067 |

**Finer, equal row tiles** (`fine_rows`, default 1). With a shared packed B a tile was one MC block
of rows (240) times a group of B panels, and the last block was what was left: m = 256 gave 240 + 16
rows. With few B panels (n = 512 is 32 panels for 12 threads) a thread had two or three large tiles,
and one tile more or less was a difference nobody could take over: in the profile the threads spent
18-33% of the call waiting. Now the rows are split into equal blocks (132 + 124), and into more of
them (down to 24 rows) until every thread has 16 tiles.

| shape, 12 threads, GFLOP/s (3 alternating runs each) | MC blocks | fine rows |
|---|---|---|
| 256 x 512 x 784 | 898, 921, 912 | 985, 974, 888 |
| 512 x 512 x 512 | 965, 946, 969 | 1015, 1027, 988 |
| 784 x 128 x 1152 | 910, 745, 628 | 943, 943, 929 |
| 3136 x 64 x 576 | 599, 517, 547 | 624, 791, 805 |
| 64 x 512 x 784 | 690, 532, 634 | 674, 689, 694 |

That changes when private B (section 23) is the better choice: its tiles are whole columns of B
panels and cannot be split by rows. It is now used with at least 4 B panels per thread, or with
fewer than 96 rows (too few to split):

| shape, 12 threads | private B | shared B, fine rows |
|---|---|---|
| 196 x 256 x 2304 | 616-680 | 892-949 |
| 128 x 256 x 512 | 561-563 | 630-634 |
| 128 x 512 x 512 | 796-801 | 858-863 |
| 64 x 256 x 128 | 322-345 | 222-235 |
| 64 x 512 x 784 | 686-702 | 653-675 |

**What the pool costs, and more threads for small products.** `thread_pool_benchmark` times a team
whose threads do nothing: 0.15 us for 2 threads, 0.7 us for 6, 1.6 us for 12, 3.2 us for 24; a
barrier adds 0.2-0.4 us. So a thread is worth using for much less work than under OpenMP:
`min_macs_per_thread` went from 512K to 256K multiply-adds (128K and 64K are no better).

| shape, GFLOP/s | 512K | 256K | 128K |
|---|---|---|---|
| 128 x 128 x 64 (attention scores) | 130 | 204 | 179 |
| 128 x 128 x 128 | 206 | 276 | 266 |
| 256 x 256 x 16 | 118 | 188 | 181 |
| 32 x 128 x 128 | 69 | 96 | 133 |

**The calling thread is not pinned for small products.** Workers stay pinned from call to call; the
caller is pinned at the start of every call and released at the end, two system calls that take about
5 us together (measured with timers around the phases of a 16 x 512 x 784 call: 1.2 us set-up, 5.2 us
pinning, 31 us in the team). Below 12M multiply-adds the caller is now left where it is:
16 x 512 x 784 342 -> 400 GFLOP/s, 784 x 512 x 16 414 -> 483. Above that it loses (64 x 512 x 784:
708 -> 621 without the pin).

**Tried, no gain.** A team without any barrier (`private_a`: for a single-step product with a small
A every thread packs its own copy, so nothing is shared): no measurable change, the barriers were
not the cost (it is kept, default on, because a late thread then holds nobody up). Input gradients
(B stored transposed) were added to the benchmark to look for a slow path: there is none, they are
1.08x to 2.97x ahead.

**Where a small product's time goes now** (16 x 512 x 784 on 12 threads, 32 us per call): kernel
13 us per thread, packing 9 us (B is copied on every call although the weights have not changed),
about 10 us waiting for the slowest thread. Packing is 41% of the busy time at 16 rows, 23% at 64,
11% at 256: that is what packing the weights once would remove (open item).

**The 25 shapes after this section** (`gemm_shapes_openblas_benchmark`, defaults, GFLOP/s, each
library at its best of 1, 12 and 24 threads; "before" is the result of section 24):

| shape | m | n | k | before | ours | OpenBLAS | ratio |
|---|---|---|---|---|---|---|---|
| mlp 784->512, batch 1 | 1 | 512 | 784 | 38 | 39 | 3 | 13.2x |
| mlp 784->512, batch 16 | 16 | 512 | 784 | 365 | 404 | 74 | 5.46x |
| mlp 784->512, batch 64 | 64 | 512 | 784 | 681 | 694 | 228 | 3.04x |
| mlp 784->512, batch 256 | 256 | 512 | 784 | 900 | 978 | 583 | 1.68x |
| mlp 512->10, batch 64 | 64 | 10 | 512 | 38 | 38 | 32 | 1.17x |
| mlp 4096->4096, batch 32 | 32 | 4096 | 4096 | 430 | 455 | 376 | 1.21x |
| mlp 4096->4096, batch 256 | 256 | 4096 | 4096 | 992 | 1018 | 927 | 1.10x |
| transformer 768->768, 128 tokens | 128 | 768 | 768 | 992 | 965 | 440 | 2.19x |
| transformer 768->768, 2048 tokens | 2048 | 768 | 768 | 1024 | 1098 | 897 | 1.22x |
| transformer 768->3072, 512 tokens | 512 | 3072 | 768 | 1164 | 1133 | 920 | 1.23x |
| transformer 3072->768, 512 tokens | 512 | 768 | 3072 | 1046 | 1065 | 942 | 1.13x |
| transformer 768->3072, 8192 tokens | 8192 | 3072 | 768 | 1156 | 1161 | 982 | 1.18x |
| attention scores 128x128, depth 64 | 128 | 128 | 64 | 145 | 241 | 65 | 3.69x |
| logits 768->32000, batch 64 | 64 | 32000 | 768 | 629 | 675 | 307 | 2.20x |
| conv im2col 3136 px, 576->64 | 3136 | 64 | 576 | 832 | 832 | 601 | 1.38x |
| conv im2col 784 px, 1152->128 | 784 | 128 | 1152 | 895 | 924 | 542 | 1.71x |
| conv im2col 196 px, 2304->256 | 196 | 256 | 2304 | 702 | 952 | 460 | 2.07x |
| conv im2col 12544 px, 147->64 | 12544 | 64 | 147 | 732 | 582 | 472 | 1.23x |
| weight grad 768x3072, batch 64 | 768 | 3072 | 64 | 909 | 949 | 350 | 2.72x |
| weight grad 4096x4096, batch 256 | 4096 | 4096 | 256 | 872 | 1052 | 775 | 1.36x |
| weight grad 784x512, batch 16 | 784 | 512 | 16 | 271 | 478 | 69 | 6.95x |
| input grad 784<-512, batch 64 | 64 | 784 | 512 | - | 764 | 257 | 2.97x |
| input grad 4096<-4096, batch 256 | 256 | 4096 | 4096 | - | 1035 | 957 | 1.08x |
| input grad 768<-3072, 512 tokens | 512 | 768 | 3072 | - | 1100 | 935 | 1.18x |
| input grad 3072<-768, 512 tokens | 512 | 3072 | 768 | - | 1216 | 894 | 1.36x |

Ahead on 25 of 25, geometric mean 1.94x. Two same-thread-count cells are behind, both on 12 threads:
256 x 4096 x 4096 (890 against 927) and its input gradient (952 against 957); on 24 threads both are
ahead. One shape went down: 12544 x 64 x 147 (732 -> 582). It has only 4 B panels and its results
vary between runs by more than that in every configuration (300 to 558 with the same settings); see
the open items. Repeated runs in this section differ more than those of sections 22-24 did (the
tables above give the individual runs where that matters).

**A caller on a pinned worker's core.** The square comparison after these changes had one cell
behind OpenBLAS: n = 128 on 2 threads, 87 GFLOP/s (165 the day before, 94 on one thread). Repeating
it gave either about 160 or about 90, at random per run, and with pinning off always 160. Pool
workers stay pinned from call to call, worker w on core w, but the caller of a small product is not
pinned (it never was below `min_macs_to_pin`), so it can be running on the core of one of the
workers, and the two then share that core for the whole call. Now the caller looks up the core it is
on (`current_core_index`, no system call); if a worker of the team is pinned there, that worker is
left out (`pool_run`'s `skip` argument) and the next worker, on a core the team does not use, takes
its place. Four runs after the fix: n = 128 on 2 threads 162, 161, 161, 161; n = 96 148, 146, 146,
147; n = 160 175, 175, 176, 176.

**Thread count capped by the B panels** for products below `min_macs_to_pin`: at most half as many
threads as panels (a tile cannot be narrower than a panel). n = 128 (8 panels): 235 GFLOP/s on 8
threads, 275 on 4.

### 26. Chiplets divide the rows for narrow outputs; B packed once

**Row split** (`PackedGemmBlocking::split_rows`, default 1). The chiplet split of section 17 gives
each chiplet its share of the columns of C, its own B panels and its own copy of A. A convolution
done as im2col with 64 output channels has 4 B panels: each chiplet then got 2 panels and packed all
of A for them (7 MB at 3136 x 64 x 576, twice). Packing was 30-60% of such a call, and the results
varied between runs by a factor of two. With fewer than 2 B panels per thread (and at least 4 A
panels per thread) the groups now divide the rows instead: each packs only its own rows of A, once,
into the one shared buffer, and its own copy of the small packed B.

| shape, 12 threads, GFLOP/s (3 alternating runs each) | columns | rows |
|---|---|---|
| 3136 x 64 x 576 | 667, 816, 763 | 954, 960, 945 |
| 12544 x 64 x 147 | 579, 600, 574 | 811, 886, 825 |
| 6272 x 32 x 288 | 535, 533, 589 | 737, 796, 745 |
| 1024 x 128 x 128 | 700, 669, 691 | 766, 755, 758 |
| 784 x 128 x 1152 | 926, 913, 926 | 952, 1015, 999 |
| 2048 x 256 x 512 | 1070, 1060, 1034 | 1071, 1075, 1064 |

A wider limit (4 or 8 B panels per thread) gains nothing on 512 to 1024 columns and costs
784 x 512 x 16 (436-456 -> 340-350), so it stays at 2.

**The 25 shapes with the row split** (defaults, each library at its best of 1, 12, 24 threads):
ahead on 25 of 25, geometric mean 2.01x (section 25: 1.94x). The convolutions: 3136 px 832 -> 977
GFLOP/s, 784 px 924 -> 1008, 196 px 952 -> 957, 12544 px 582 -> 900.

**B packed once** (`pack_b_f32`, `matmul_f32_prepacked`, class `PackedB`). A layer that is only
evaluated multiplies by the same weights on every call, and every call packed them again: 41% of
the threads' busy time at 16 x 512 x 784, 23% at 64 rows, and 58% at 32 x 4096 x 4096. `pack_b_f32`
packs B once into the layout the micro-kernel reads (for each depth block of KC rows, the 16-column
panels one after the other; k x n floats with n rounded up to 16). `matmul_f32_prepacked` then
runs the usual threaded paths without the B packing: with few rows the tiles of private B (section
23) read their panels straight from the object, with many rows the row tiles of section 25 do, and
one row has its own kernel over the packed panels (`row_times_packed`, four partial sums per panel
so the additions do not wait for each other). The object owns its copy and is move-only. It keeps
the depth block it was packed with, and the product throws if the kernel tile has been changed
since.

A first version sent every prepacked product down the few-rows path. That made the shapes with many
rows much slower (3136 x 64 x 576 fell to 0.60x of OpenBLAS), because those tiles cannot be split
by rows; the layout is now chosen by the same rule as without prepacking.

`gemm_shapes_openblas_benchmark prepack=1` (B packed outside the timing), GFLOP/s:

| shape | m x n x k | 1 thread | prepacked | 12 threads | prepacked |
|---|---|---|---|---|---|
| mlp 784->512, batch 1 | 1 x 512 x 784 | 39 | 39 | 39 | 39 |
| mlp 784->512, batch 16 | 16 x 512 x 784 | 66 | 92 | 405 | 548 |
| mlp 784->512, batch 64 | 64 x 512 x 784 | 93 | 103 | 709 | 797 |
| mlp 784->512, batch 256 | 256 x 512 x 784 | 103 | 106 | 981 | 1021 |
| mlp 512->10, batch 64 | 64 x 10 x 512 | 37 | 47 | 37 | 47 |
| mlp 4096->4096, batch 32 | 32 x 4096 x 4096 | 69 | 86 | 527 | 812 |
| mlp 4096->4096, batch 256 | 256 x 4096 x 4096 | 101 | 105 | 916 | 1016 |
| transformer 768->768, 128 tokens | 128 x 768 x 768 | 99 | 105 | 965 | 1060 |
| transformer 768->3072, 512 tokens | 512 x 3072 x 768 | 105 | 108 | 977 | 1198 |
| logits 768->32000, batch 64 | 64 x 32000 x 768 | 86 | 98 | 672 | 915 |
| conv im2col 196 px, 2304->256 | 196 x 256 x 2304 | 101 | 105 | 951 | 1012 |
| input grad 784<-512, batch 64 | 64 x 784 x 512 | 96 | 103 | 765 | 802 |

No shape is slower with prepacking; with thousands of rows it makes no difference (packing B was
already a small part). Against OpenBLAS, which has no such call, the prepacked batch-16 layer is
7.5x on 12 threads and 32 x 4096 x 4096 is 2.1x.

The tensor-level `matmul` does not use it yet: a layer has to own the `PackedB` and remake it when
its weights change (open item).

### 27. MKL and AOCL-BLIS in the shapes benchmark

Until here every comparison was with OpenBLAS. For the shapes a network multiplies, the libraries
to beat are Intel MKL and, on this processor, AMD's own AOCL-BLIS. Both are now in
`gemm_shapes_openblas_benchmark`. No kernel changed in this section.

**How they are called.** The three libraries export the same BLAS names, so they cannot be linked
into one program. OpenBLAS stays linked; MKL (`mkl_rt`, `cblas_sgemm`) and AOCL-BLIS (`sgemm_`,
the entry point with AMD's small-matrix and thread-count decisions) are opened from their DLLs at
run time (`benchmarks/blas/reference_blas.hpp`). All libraries are timed in one process, alternating,
three rounds, as before. Setup: [BENCHMARKING.md](BENCHMARKING.md#comparing-against-mkl-and-aocl-blis).

**What was done to be fair to them.**

- Seven thread counts (1, 2, 4, 6, 8, 12, 24); each library is taken at its own best.
- Two runs: the libraries' defaults, and `OMP_PLACES=cores OMP_PROC_BIND=close`, which binds the
  threads of MKL and AOCL-BLIS to cores as ours are. The table takes the better of the two runs for
  every library, ours included. Binding helped MKL on large products (4096 x 4096 with batch 256:
  582 -> 789) and AOCL-BLIS on some (32 x 4096 x 4096: 173 -> 540), and made no difference to us.
- A 300 ms pause before each library: the OpenMP workers of MKL and AOCL-BLIS spin for 200 ms after
  a call and would take cores from the next library.
- The calling thread, which our matmul may leave pinned to a core, is released before each of them.
- MKL keeps its default dynamic mode, in which the thread count is an upper limit.
- Each OpenMP runtime is started from a thread that may run anywhere. Without this, the first
  runtime bound the main thread to one core and the second one took that core for the whole
  machine (AOCL-BLIS dropped to 0-3 GFLOP/s in a first trial).
- Leaving a library out (`mkl=0`, `aocl=0`) did not change the numbers of the others beyond noise
  on the two shapes where this was checked.

MKL on this AMD processor loads `mkl_def`, which has an AVX2 kernel for Zen (about 100 GFLOP/s on
one thread, the same as ours): that is what MKL gives an AMD user without tricks. AOCL-BLAS 5.2.0 is
the conda-forge build and selects its zen3 configuration.

**Result** (Ryzen 9 5900X, GFLOP/s, each library at its best thread count, better of the two runs;
the last three columns are ours divided by theirs):

| shape | m x n x k | ours | OpenBLAS | MKL | AOCL | / OpenBLAS | / MKL | / AOCL |
|---|---|---|---|---|---|---|---|---|
| mlp 784->512, batch 1 | 1 x 512 x 784 | 40 | 3 | 26 | 37 | 13.33 | 1.54 | 1.08 |
| mlp 784->512, batch 16 | 16 x 512 x 784 | 419 | 116 | 135 | 231 | 3.61 | 3.10 | 1.81 |
| mlp 784->512, batch 64 | 64 x 512 x 784 | 702 | 284 | 321 | 367 | 2.47 | 2.19 | 1.91 |
| mlp 784->512, batch 256 | 256 x 512 x 784 | 987 | 553 | 682 | 444 | 1.78 | 1.45 | 2.22 |
| mlp 512->10, batch 64 | 64 x 10 x 512 | 38 | 32 | 16 | 60 | 1.19 | 2.38 | 0.63 |
| mlp 4096->4096, batch 32 | 32 x 4096 x 4096 | 529 | 391 | 249 | 540 | 1.35 | 2.12 | 0.98 |
| mlp 4096->4096, batch 256 | 256 x 4096 x 4096 | 1020 | 937 | 789 | 617 | 1.09 | 1.29 | 1.65 |
| transformer 768->768, 128 tok | 128 x 768 x 768 | 969 | 449 | 576 | 615 | 2.16 | 1.68 | 1.58 |
| transformer 768->768, 2048 tok | 2048 x 768 x 768 | 1100 | 779 | 720 | 760 | 1.41 | 1.53 | 1.45 |
| transformer 768->3072, 512 tok | 512 x 3072 x 768 | 1148 | 828 | 732 | 840 | 1.39 | 1.57 | 1.37 |
| transformer 3072->768, 512 tok | 512 x 768 x 3072 | 1072 | 947 | 1028 | 1004 | 1.13 | 1.04 | 1.07 |
| transformer 768->3072, 8192 tok | 8192 x 3072 x 768 | 1183 | 1033 | 832 | 1137 | 1.15 | 1.42 | 1.04 |
| attention scores 128x128, d 64 | 128 x 128 x 64 | 242 | 67 | 95 | 128 | 3.61 | 2.55 | 1.89 |
| logits 768->32000, batch 64 | 64 x 32000 x 768 | 670 | 472 | 224 | 812 | 1.42 | 2.99 | 0.83 |
| conv im2col 3136 px, 576->64 | 3136 x 64 x 576 | 986 | 594 | 584 | 992 | 1.66 | 1.69 | 0.99 |
| conv im2col 784 px, 1152->128 | 784 x 128 x 1152 | 1019 | 530 | 741 | 954 | 1.92 | 1.38 | 1.07 |
| conv im2col 196 px, 2304->256 | 196 x 256 x 2304 | 959 | 500 | 717 | 598 | 1.92 | 1.34 | 1.60 |
| conv im2col 12544 px, 147->64 | 12544 x 64 x 147 | 905 | 583 | 507 | 1034 | 1.55 | 1.79 | 0.88 |
| weight grad 768x3072, batch 64 | 768 x 3072 x 64 | 934 | 414 | 468 | 753 | 2.26 | 2.00 | 1.24 |
| weight grad 4096x4096, batch 256 | 4096 x 4096 x 256 | 1056 | 787 | 713 | 1128 | 1.34 | 1.48 | 0.94 |
| weight grad 784x512, batch 16 | 784 x 512 x 16 | 482 | 117 | 131 | 238 | 4.12 | 3.68 | 2.03 |
| input grad 784<-512, batch 64 | 64 x 784 x 512 | 769 | 298 | 335 | 560 | 2.58 | 2.30 | 1.37 |
| input grad 4096<-4096, batch 256 | 256 x 4096 x 4096 | 1063 | 962 | 864 | 580 | 1.10 | 1.23 | 1.83 |
| input grad 768<-3072, 512 tok | 512 x 768 x 3072 | 1099 | 953 | 998 | 1007 | 1.15 | 1.10 | 1.09 |
| input grad 3072<-768, 512 tok | 512 x 3072 x 768 | 1213 | 908 | 700 | 903 | 1.34 | 1.73 | 1.34 |

| against | geometric mean | we are faster on |
|---|---|---|
| OpenBLAS 0.3.34 | 1.86x | 25 of 25 |
| MKL 2026.2 | 1.76x | 25 of 25 |
| AOCL-BLAS 5.2.0 | 1.29x | 19 of 25 (2 more within 2%) |
| the fastest of the three on each shape | 1.21x | 19 of 25 |

In the two runs separately the geometric means against AOCL-BLIS were 1.42x (defaults) and 1.31x
(bound), with 20 of 25 shapes ahead in each. The raw tables of both runs are in
[benchmarks/asja-ryzen9-5900x-2026-11-11.md](benchmarks/asja-ryzen9-5900x-2026-11-11.md).

**Where AOCL-BLIS is ahead.**

| shape | ours | AOCL | what it shows |
|---|---|---|---|
| mlp 512->10, batch 64 (64 x 10 x 512) | 38 | 60 | The narrow output that fills 10 of the 16 columns of our tile (already an open item). AOCL does it on one thread at 59 |
| logits 768->32000, batch 64 | 670 | 812 | Few rows, a very wide B. At 8 threads we are level (536 vs 568); AOCL keeps gaining to 12 threads and we do not |
| conv im2col 12544 px, 147->64 | 905 | 1034 | Thousands of rows, short depth, narrow output; AOCL was ahead only in the bound run (936 vs 895 by default) |
| weight grad 4096x4096, batch 256 | 1056 | 1128 | Large and square in m and n, depth 256; AOCL is ahead at 12 threads in both runs |

Two more are level within noise (conv 3136 px 0.99x, 32 x 4096 x 4096 0.98x). On one thread the gap
is small: MKL or AOCL-BLIS is level with us or ahead on 10 of the 25 shapes (the batch-16 layer: 78
and 72 against our 66). The advantage we have is in the threaded runs of small and medium products, where the
other libraries scale poorly (batch 16: 419 against 231, 135 and 116; attention scores: 242 against
128, 95 and 67).

**How far to trust it.** One run of each table on a machine that was not quiet (our own numbers were
about 10-15% below those of section 26 in the first run), 3 rounds, medians. Differences under about
5% are noise. One processor with two chiplets; nothing here says how the comparison goes on an EPYC
or on Intel hardware, where MKL uses its own AVX2 or AVX-512 kernels. The prepacked path
(section 26) was not part of this comparison.

### 28. The shapes where AOCL-BLIS was ahead

Section 27 left four shapes behind AOCL-BLIS. Each had a different cause.

**Narrow outputs: dot products (`narrow`).** 64 x 10 x 512 is a classifier head with 10 classes.
The 6 x 16 tile computes 16 columns whether they exist or not (10/16 of the arithmetic is used), and
all of A is packed for a product that takes microseconds. For n below 16 every element of C is now
a dot product along the depth, C[i, j] = A[i, :] . B[:, j], eight depth steps per FMA: no lane is
wasted whatever n is. A is read in place (its rows must be contiguous along the depth, otherwise
the tile path is used); the n columns of B are copied once into n contiguous rows. Two rows of A
times up to six columns of B are 12 sums in 12 registers (10 columns are done as 5 + 5; with one or
two columns, four rows at a time). Threads take whole runs of rows. The results differ from the tile
kernel's in the last bits (eight partial sums per element).

A first version computed the transposed product with the 6 x 16 tile (the 10 columns along the
6-row side). It reached 53 GFLOP/s, because A still had to be packed; the dot products reach 70-74.

**Independent rows (`independent_rows`).** A convolution as im2col with 64 output channels has many
rows and 4 B panels. When there is one depth step and the packed B fits in half an L2, each thread
now packs its own copy of B (37 KB here) and takes blocks of rows: it packs those rows of A into its
own buffer and multiplies them. Nothing is shared, so there is no barrier; each thread owns a run
of the blocks and takes from the others only when it is done. 3136 x 64 x 576: 946-961 -> 1060-1089.

**Both hardware threads for short depths.** With a depth of 147 the kernel returns to C after few
steps and the threads wait for A and C much of the time. The second hardware thread of each core
works in those gaps: 12544 x 64 x 147 on 24 against 12 threads 914 -> 1040, 784 x 512 x 16
460 -> 530, 768 x 3072 x 64 925 -> 978. Deeper products lose (3136 x 64 x 256 -9%, 512 x 512 x 128
-5%, 256 x 256 x 128 -21%), so the rule is narrow: products with at least 512 rows and a depth of at
most 96, and independent-rows products up to a depth of 160. Everything else below 2^30
multiply-adds stays at one thread per core, as before.

**Smaller private B chunks.** On a team, the B panels a thread packs for one tile now take a fifth
of the L2 (2 panels at a depth of 768) instead of half (5 panels). Measured on 12 threads, 5 rounds,
twice: logits 64 x 32000 x 768 655 -> 727, 32 x 4096 x 4096 513 -> 594, 256 x 4096 x 4096
914 -> 1048 and its input gradient 960 -> 1116; the shapes with 512 columns already used one panel
and do not change. One panel is no better than two. On one thread the larger chunk stays (it is
faster there: 69 against 64 at 32 x 4096 x 4096).

**Tiles that fit the L2 at a short depth (`tile_fit`).** 4096 x 4096 x 256 used tiles of 240 rows
by 24 B panels: 246 KB of A plus 393 KB of B, more than the L2, so the B panels came from L3 again
for every A panel. A tile is now no wider than the B panels that fit in three quarters of the L2
together with its rows (8 panels here). 1054 -> 1146-1158; the weight gradient 1056 -> 1117-1141.
At the usual depth of 768 the rows alone exceed the L2 and the rule does not apply.

**Tried and not kept.** Streaming (non-temporal) stores for a C larger than the L3: no measurable
change on 4096 x 4096 x 256 (1151 against 1149), removed.

**Result** (same method as section 27: seven thread counts, two runs, better of the two for every
library; GFLOP/s):

| shape | m x n x k | ours | OpenBLAS | MKL | AOCL | / OpenBLAS | / MKL | / AOCL |
|---|---|---|---|---|---|---|---|---|
| mlp 784->512, batch 1 | 1 x 512 x 784 | 39 | 3 | 25 | 37 | 13.00 | 1.56 | 1.05 |
| mlp 784->512, batch 16 | 16 x 512 x 784 | 419 | 115 | 136 | 255 | 3.64 | 3.08 | 1.64 |
| mlp 784->512, batch 64 | 64 x 512 x 784 | 701 | 284 | 321 | 406 | 2.47 | 2.18 | 1.73 |
| mlp 784->512, batch 256 | 256 x 512 x 784 | 988 | 590 | 680 | 622 | 1.67 | 1.45 | 1.59 |
| mlp 512->10, batch 64 | 64 x 10 x 512 | 70 | 32 | 16 | 60 | 2.19 | 4.38 | 1.17 |
| mlp 4096->4096, batch 32 | 32 x 4096 x 4096 | 614 | 388 | 290 | 552 | 1.58 | 2.12 | 1.11 |
| mlp 4096->4096, batch 256 | 256 x 4096 x 4096 | 1050 | 908 | 780 | 620 | 1.16 | 1.35 | 1.69 |
| transformer 768->768, 128 tok | 128 x 768 x 768 | 971 | 449 | 590 | 537 | 2.16 | 1.65 | 1.81 |
| transformer 768->768, 2048 tok | 2048 x 768 x 768 | 1104 | 733 | 794 | 967 | 1.51 | 1.39 | 1.14 |
| transformer 768->3072, 512 tok | 512 x 3072 x 768 | 1158 | 907 | 766 | 764 | 1.28 | 1.51 | 1.52 |
| transformer 3072->768, 512 tok | 512 x 768 x 3072 | 1089 | 945 | 1020 | 1012 | 1.15 | 1.07 | 1.08 |
| transformer 768->3072, 8192 tok | 8192 x 3072 x 768 | 1187 | 1027 | 836 | 1151 | 1.16 | 1.42 | 1.03 |
| attention scores 128x128, d 64 | 128 x 128 x 64 | 228 | 67 | 95 | 128 | 3.40 | 2.40 | 1.78 |
| logits 768->32000, batch 64 | 64 x 32000 x 768 | 811 | 462 | 225 | 816 | 1.76 | 3.60 | 0.99 |
| conv im2col 3136 px, 576->64 | 3136 x 64 x 576 | 1089 | 602 | 586 | 996 | 1.81 | 1.86 | 1.09 |
| conv im2col 784 px, 1152->128 | 784 x 128 x 1152 | 1018 | 531 | 755 | 947 | 1.92 | 1.35 | 1.07 |
| conv im2col 196 px, 2304->256 | 196 x 256 x 2304 | 955 | 498 | 722 | 673 | 1.92 | 1.32 | 1.42 |
| conv im2col 12544 px, 147->64 | 12544 x 64 x 147 | 1058 | 585 | 504 | 924 | 1.81 | 2.10 | 1.15 |
| weight grad 768x3072, batch 64 | 768 x 3072 x 64 | 992 | 380 | 489 | 731 | 2.61 | 2.03 | 1.36 |
| weight grad 4096x4096, batch 256 | 4096 x 4096 x 256 | 1141 | 787 | 723 | 1099 | 1.45 | 1.58 | 1.04 |
| weight grad 784x512, batch 16 | 784 x 512 x 16 | 539 | 116 | 136 | 224 | 4.65 | 3.96 | 2.41 |
| input grad 784<-512, batch 64 | 64 x 784 x 512 | 770 | 299 | 333 | 534 | 2.58 | 2.31 | 1.44 |
| input grad 4096<-4096, batch 256 | 256 x 4096 x 4096 | 1134 | 974 | 869 | 674 | 1.16 | 1.30 | 1.68 |
| input grad 768<-3072, 512 tok | 512 x 768 x 3072 | 1099 | 950 | 997 | 1000 | 1.16 | 1.10 | 1.10 |
| input grad 3072<-768, 512 tok | 512 x 3072 x 768 | 1218 | 832 | 691 | 715 | 1.46 | 1.76 | 1.70 |

| against | geometric mean | we are faster on | section 27 |
|---|---|---|---|
| OpenBLAS 0.3.34 | 1.99x | 25 of 25 | 1.86x |
| MKL 2026.2 | 1.85x | 25 of 25 | 1.76x |
| AOCL-BLAS 5.2.0 | 1.35x | 24 of 25, 1 level (logits 0.99x) | 1.29x, 19 of 25 |
| the fastest of the three on each shape | 1.28x | 24 of 25 | 1.21x |

In the two runs separately we were ahead of AOCL-BLIS on 24 of 25 (defaults; logits 810 against
816) and 25 of 25 (bound; logits 811 against 801). The square sizes were rerun against OpenBLAS
(128 to 4096) and show no change beyond noise. Raw tables:
[benchmarks/asja-ryzen9-5900x-2026-11-11.md](benchmarks/asja-ryzen9-5900x-2026-11-11.md).

**How far to trust it.** As in section 27: one run of each table on a machine that was not quiet.
Three of the four margins are small (logits level, the weight gradient 1.04x, 8192 tokens 1.03x) and
could go either way on another day; the convolution (1.15x) and the narrow output (1.17x) are clear.
The thresholds of this section (depths 96 and 160, a fifth of the L2, three quarters of the L2) were
set on this one processor.

### 29. How large network products get, and whether our shapes are realistic

The square sweep stops at n = 8192 and the shapes benchmark at 12544 rows, 32000 columns and depth
4096. This section checks those limits against published model sizes. It is research only: nothing
was timed. Shapes are written as in the benchmark, rows x columns x depth (m x n x k).

**Published sizes.**

| Source | Width (depth k) | Output (n) | Rows (m) |
|---|---|---|---|
| Llama 3 8B / 70B / 405B | 4096 / 8192 / 16384 | feed-forward 14336 / 28672 / 53248; vocabulary 128000 | batch x sequence |
| GPT-3 175B | 12288 | feed-forward 4 x 12288 | batch x sequence |
| ViT Base / Large / Huge | 768 / 1024 / 1280 | MLP 3072 / 4096 / 5120 | 197 tokens per image; pretraining batch 4096 images (about 807K rows) |
| ResNet-50, last stage (3x3 convolution as im2col) | 4608 (512 x 3 x 3) | 512 | 49 pixels per image |
| DeepBench, 160 training GEMMs | 512 to 500000 | 35 to 8448 | 8 to 48000 |

DeepBench (Baidu's benchmark suite) calls the output dimension M and the batch N; the table maps them
to our convention. Its largest near-square products are 9124 x 5124 x 4096 and 7000 x 4096 x 4096.
Square products larger than 8192 appear only as the weight-shaped products of the largest language
models, which are trained on GPUs. At n = 16384 the three float32 matrices take 3 GB together.

**Our 25 shapes against this.** Every shape is a real layer:

- The MLP shapes (784 -> 512, 4096 -> 4096) and the transformer shapes (768 -> 768, 768 <-> 3072)
  are the widths of BERT-base, GPT-2 small and ViT-Base.
- The four im2col shapes are the ResNet-18/34 convolutions for one 224 x 224 image (12544 px
  147 -> 64, 3136 px 576 -> 64, 784 px 1152 -> 128, 196 px 2304 -> 256).
- Logits at 32000 columns match the Llama 2 / Mistral vocabulary.

So the benchmark is valid as it stands. It covers the sizes of 2018-2020 models and leaves out the
large end:

| Not covered | Published size | Our largest |
|---|---|---|
| Transformer width | 4096-16384 | 768 (4096 only in the MLP shapes) |
| Feed-forward output | 14336-53248 | 3072 |
| Vocabulary | 128000 (Llama 3), 50257 (GPT-2) | 32000 |
| Rows | 48000 (DeepBench), about 800K (ViT pretraining batch) | 12544 |
| Very deep, few columns | 512 x 8 x 500000 (DeepBench) | depth 4096 |
| Batched convolution | 32 images: 100352 px x 64 x 576 | one image |
| ResNet-50 last stage | 49 px x 512 x 4608 | not present |

**Proposed additions** (m x n x k, each matrix at most about 1.5 GB in float32):

| Shape | Represents |
|---|---|
| 512 x 14336 x 4096 | Llama 3 8B feed-forward |
| 512 x 8192 x 8192 | 70B-class attention projection |
| 256 x 50257 x 768 | GPT-2 logits |
| 7680 x 48000 x 2560 | DeepBench's largest training product |
| 512 x 8 x 500000 | DeepBench, very deep with few columns |
| 100352 x 64 x 576 | convolution as im2col, batch of 32 |

A 128000-column logits product at depth 4096 needs 2 GB for the weights alone, so it is left out
unless it is wanted specifically.

Sources: [Llama 3 paper](https://arxiv.org/pdf/2407.21783),
[Llama 3.1 deployment paper](https://arxiv.org/pdf/2603.05692),
[DeepBench `gemm_problems.h`](https://github.com/baidu-research/DeepBench/blob/master/code/kernels/gemm_problems.h),
[GPT-3 sizes](https://aizi.substack.com/p/how-does-gpt-3-spend-its-175b-parameters),
[ViT](https://huggingface.co/docs/transformers/en/model_doc/vit),
[ViT pretraining recipe](https://docs.nvidia.com/nemo-framework/user-guide/24.07/nemotoolkit/vision/vit.html),
[ResNet-50 layer table](https://arxiv.org/pdf/1803.06131).
The GPT-2 vocabulary (50257) and the Llama 2 / Mistral vocabulary (32000) are from memory and were
not checked against a source.

### 30. Kernels for AVX-512 and ARM (NEON), not yet measured

Until now the optimized path existed only for x86-64 with AVX2. On an ARM Mac (the team's M3 Pro),
one `#if defined(__x86_64__)` left out the whole packed GEMM, so `matmul` ran the plain i-k-j loops
of `blas.cpp`. Packing, blocking, threading, private B and the work split are plain C++, so now
only the micro-kernel and the AVX2 special paths depend on the instruction set:

| Kernel | Where | Chosen | Tile | Registers |
|---|---|---|---|---|
| `kernel_6x16` (unchanged) | x86-64 with AVX2 + FMA | run time (CPUID) | 6 x 16 | 12 accumulators + 2 B + 1 A of 16 |
| `kernel_12x32_avx512` (`gemm_kernel_avx512.hpp`) | x86-64 with AVX-512F | run time, `shape = 12` is set by `initial_blocking` | 12 x 32 | 24 + 2 + 1 of 32 |
| `kernel_8x12_neon` (`gemm_kernel_neon.hpp`) | 64-bit ARM | compile time (NEON is always there) | 8 x 12 | 24 + 3 + 2 of 32, A used by lane (FMLA by element) |

None of the machines we have can run the new ones (the 5900X and the laptops have no AVX-512, and
no one has run the new code on the M3 Pro), so their design takes over what was measured here:

- **Block sizes.** For 12 x 32, KC = 384 and MC = 480. That gives the same A panel (18 KB),
  B panel (48 KB) and A block (720 KB) as the 6 x 16 kernel with the measured KC = 768 and
  MC = 240. NEON keeps MC = 240 and KC = 768. Its panels are 24 KB and 36 KB, inside the 64-128 KB
  L1 of these cores.
- **Prefetch.** The AVX-512 kernel prefetches its C tile with write intent before the depth loop.
  This is prefetch 5, the measured default (section 21).
- **Loop order.** Loop order 1 (hold the A panel) when a B panel does not fit in L1. The rule is
  now computed from the selected kernel's panel width, not a fixed 16.
- **Shared code.** Everything else is shared unchanged: thread pool, pinning (none on macOS, which
  has no API for it), private B, static items, tile fit, independent rows.

What the new paths do not have yet:

- **ARM packing.** The packers on ARM are the scalar reference (B rows of 12 copy as contiguous
  runs; A is a strided transpose).
- **ARM special paths.** The AVX2 one-row and narrow-output paths are x86 only. On ARM those
  products go through the packed kernel.
- **AVX-512 A packing.** With 12 rows, A packing uses the scalar path, because only the 6-row A
  packer is vectorized. B packing uses the AVX2 packers, which now also take 32-column panels.
- **Apple core types.** The M3 Pro's performance and efficiency cores get equal shares of the
  work, so the work-stealing of static items is all that balances them.

Cache sizes on ARM come from `sysctl` on macOS (the performance cores' `hw.perflevel0.*`) and
from sysfs on Linux. `MENSURFLOW_GEMM_NO_AVX512=1` keeps the AVX2 kernel on an AVX-512 CPU, so the
two can be compared there.

**Checks done:**

- Both kernels were checked against a float64 reference on this machine, with the intrinsics
  emulated in plain C++: depths 1-333, store and accumulate.
- The packer test now covers 32- and 12-column B panels (AVX2 and scalar) and 8-row A panels.
- `gemm_packed.cpp` and both GEMM tests compile without warnings for `aarch64-macos` and
  `aarch64-linux-gnu` (Zig's clang).
- In the generated code the NEON inner loop is 3 B loads, 1 paired A load and 24 `fmla`. The
  AVX-512 one (clang and MSVC) is 2 loads, 12 broadcasts and 24 `vfmadd231ps` on `zmm0-23`, with
  no spills.
- The macOS CI job (`macos-latest` is Apple silicon) runs `gemm_packed_test` on the NEON kernel.

**On the 5900X nothing changes:** CPUID reports no AVX-512, so the same 6 x 16 kernel and block
sizes are chosen.

Measured on the 5900X (2026-12-02):

- **Setup.** The 25 shapes of `gemm_shapes_openblas_benchmark` at 1 and 12 threads. The builds from
  before and after this change ran alternately (old, new, old, new), 3 rounds each, and each was
  scored by its best of the two runs.
- **Result.** New / old is 1.000 (geometric mean) on one thread and 1.001 on 12. Every shape is
  between 0.97 and 1.04, within the noise of this machine. OpenBLAS in the same runs varied by
  0.98-1.19.
- **Against OpenBLAS.** The new build is 2.06x and 2.11x OpenBLAS in its two runs, the old one
  2.08x and 2.10x. Both are ahead on 25 of 25 shapes.

### 31. The packed matmul in the auto-tuner

Bakir's auto-tuner (`mf::Tuner`, `docs/AUTOTUNING.md`) could tune only the plain loops of a CPU
without the packed kernel. On every machine that runs the packed kernel it had nothing to search.
That has been every AVX2 machine, and since section 30 also ARM. Now the CPU matmul's tunable
kernel (`matmul_tunable` in `backend.cpp`, version 2) has a second region, `packed`:

| Setting | Values | Default |
|---|---|---|
| `team` | 0, then 1, 2, 4, 8, ..., the core count, half of it, all hardware threads | 0 = the built-in thread-count rules |
| `kc` | 128 to 1536, cut off at k | `PackedGemmBlocking::kc` |
| `mc` | 48 to 960, cut off at m | `mc` |
| `nc` | 512 to 8192, cut off at n | `nc` |

**How the settings reach the kernel.** They travel with the call as `PackedGemmCall`, through
`matmul_f32_packed_strided_tuned` and `matmul_f32_packed_parallel_strided_tuned`.

- The call stores them in a thread-local for its duration. Every read of the blocking
  (`call_blocking()`) happens on the calling thread before the team starts, so the workers see
  only the caller's copy, and concurrent calls never see each other's settings.
- A team size replaces every thread-count rule, including the extra threads for short depths.
- A call without settings runs exactly as before.

**Untuned speed is unchanged.** The same alternated A/B as in section 30 gave new / old of 1.000
on one thread and 0.999 on 12, every shape between 0.97 and 1.04. Tests: `gemm_packed_test` runs
11 combinations of team and block sizes, from team 1 to 64 and blocks smaller than a tile, on 6
shapes that take every path. It also checks that the global blocking is unchanged after a tuned
call. `tuning_test` now tunes on the CPU too; before, it skipped the CPU because the search space
was empty.

**A new program, `gemm_shapes_tune_benchmark`,** runs the tuner on the 25 shapes. The shape list
moved to `benchmarks/blas/gemm_shapes.hpp`, shared with `gemm_shapes_openblas_benchmark`. Options:

- `threads=`, `file=`, `retune=1`, `only=`, `shape=m,n,k,...`;
- `search=exhaustive`;
- `mintime=` (ms of timing per point).

**The 5900X, 2026-12-02** (`docs/benchmarks/tuning/asja-ryzen9-5900x-2026-12-02.txt`, one run
at 12 and 24 threads):

| | 12 threads | 24 threads |
|---|---|---|
| Geometric mean, tuned / default | 1.05x | 1.09x |
| Shapes at least 5% faster | 5 of 25 | 9 of 25 |

The large gains are on small or odd products, and mostly come from the team size, which suggests
the thread-count rules:

| Shape | 12 threads | 24 threads | Tuned settings |
|---|---|---|---|
| batch 1, 1 x 512 x 784 | 1.39x | 1.40x | team 12 instead of the 2 the one-row path takes (at least 256 columns per thread) |
| 10 classes, 64 x 10 x 512 | 1.48x | 1.48x | team 12 or 6 instead of 1 (the narrow path needs `m / 32` threads) |
| batch 16, 16 x 512 x 784 | 1.10x | 1.10x | team 12, mc 48 |
| batch 32, 32 x 4096 x 4096 | 1.07x | 1.20x | team 12 / 24, mc 48 |
| attention scores, 128 x 128 x 64 | 1.00x | 1.15x | team 6 |
| conv 12544 x 64 x 147 | 1.12x | 1.01x | team 12, kc 256, mc 48 |
| weight grad 784 x 512 x 16 | 1.00x | 1.73x | unchanged team, mc 960 |

Notes on these results:

- **Not yet checked by A/B.** These are the tuner's own measurements. The 1.73x looks like a
  noisy default: 314 GFLOP/s at 24 threads, against 526 at 12 and the 530 measured before.
- **Large products are at the defaults within noise** (1.00-1.03x at 12 threads). The default
  block sizes stand.
- **The key ignores the layout.** The tuner keys a call on m, n, k and the thread count only. So
  the input gradients (B transposed) reuse the result of the plain product with the same m, n, k,
  marked `*` in the output. The settings are valid for either layout, but may not be the best for
  the transposed one.

**What the result files are for.** On the team's machines this replaces the hand sweeps of block
sizes and thread counts (`docs/plan/MATMUL_PORTING.md`). A result that wins on most shapes of one
kind of CPU becomes a default there, behind a condition that is false on the 5900X.

### 32. The M3 Pro's first run, and what it changed

Bakir ran the NEON kernel on his Apple M3 Pro (5 performance + 6 efficiency cores) on
2026-12-02: `docs/benchmarks/bakir-m3pro-2026-12-02.md`, tuner file
`docs/benchmarks/tuning/bakir-m3pro-2026-12-02.txt`. It was one run, on battery.

| | Geometric mean over the 25 shapes |
|---|---|
| NEON vs the plain loops it replaced | **2.87x** |
| Against OpenBLAS 0.3.34 | **0.98x** (ahead on 16 of 25; 1.07-1.64x on every large product) |
| Against Accelerate (AMX units, not NEON) | 0.45x |

- **The kernel itself is fine.** One thread reaches 120-127 GFLOP/s on large products, about 95%
  of the ~130 GFLOP/s P-core peak, level with OpenBLAS.
- **11 threads beat 5 on every large product** (646 against 421-432 at 256 x 4096 x 4096). So the
  efficiency cores help even with an equal split, and the tuner never preferred 5. A weighted
  split is not urgent.
- **The losses were the two special paths, which ARM did not have.** One row, 1 x 512 x 784, ran at
  1-2 GFLOP/s (0.50x the old loops, 0.22x OpenBLAS). The 10-class head, 64 x 10 x 512, ran at
  7 GFLOP/s (0.58x). Both went through packing for a tile that is mostly empty.
- **Small products measured 3-4x lower in the shapes benchmark than in the tuner.** For
  example, 64 x 512 x 784 on 5 threads: 85-97 GFLOP/s against 394. Even one thread is affected
  (27-31 GFLOP/s, against 120 on large products). The likely cause is the benchmark's 300 ms pause
  before each library. An idle Apple core drops its clock and takes tens of milliseconds to come
  back, longer than a small product is timed (7 samples of 2 ms). Large products run for seconds,
  so they are not affected. Not yet confirmed on the M3.

**Changes (2026-12-05).**

1. **NEON one-row and narrow paths** (`gemm_special_neon.hpp`): `row_times_matrix`,
   `row_times_packed` (12-column panels) and the dot-product narrow path, all ports of the AVX2
   ones.
   - The narrow path takes 4 rows x 6 columns: 24 accumulators of the 32 registers.
   - The compiled loop (clang, aarch64) has 24 `fmla` and 5 loads per 4 depth steps, with no
     spills.
   - Checked against a float64 reference with an x86 emulation of the intrinsics: every shape of
     the test lists, strided A, transposed B, depth cut into blocks.
   - The macOS CI job runs `gemm_packed_test` on them. **Not timed on ARM yet.**
   - x86 code is unchanged except the renamed guard (`avx2_paths` -> `special_paths`,
     `NR == 16` -> `NR == row_packed_nr`).
2. **One-row thread count, all CPUs.** One row does one multiply-add per float of B it reads, so
   its time is reading B. The multiply-add rule gave 1 x 512 x 784 one thread (0.4M
   multiply-adds), and the one-row path then took at most n / 256 threads. Now it takes one thread
   per 128 KB of B and at least 32 columns per thread, one per core.
   - The 5900X, `shape=` A/B of the old exe against the new, alternated 5 times at 12 threads.
     Medians are in GFLOP/s, with the range in brackets:

     | Shape | Old | New |
     |---|---|---|
     | 1 x 512 x 784 | 39 (38-39) | 48 (41-124) |
     | 1 x 1024 x 1024 | 75 (62-79) | 104 (54-110) |
     | 1 x 768 x 3072 | 66 (56-67) | 70 (59-108) |
     | 1 x 4096 x 4096, 1 x 32000 x 768 | level (memory-bound) | level |

   - **The new numbers are bimodal:** about 45 or about 110 for the same call. B (1.6-4 MB) fits in
     the L2s of 12 cores together, so when each thread meets its columns of B in its own L2 again,
     the product runs from L2; when it does not, from L3. The low mode is still at or above the old
     number.
   - The second thread of a core was tried and dropped. 1 x 1024 x 1024 on 24 threads ran at
     49-63 GFLOP/s, against 54-104 on 12.
3. **`warm=` in the shapes benchmark:** milliseconds of calls after the pause, before timing.
   The default is 100 on macOS and 0 elsewhere, so 5900X numbers are unchanged. The header prints
   both the pause and the warm-up.

**Still open on ARM:** vectorized packers (plan step 5c); a rerun on mains power with the warm-up,
which should show the real small-product numbers; the tuner again with `retune=1`.

### 33. Where the threads wait, and calls after idle time (pool spin 2 ms -> 50 ms)

**Why.** AMD uProf (2026-11-18, `docs/worklog/asja-18-11-2026.md`) put 14% of the time of 2048³ on
24 threads in `pool_barrier`. That raised the question of whether the threads wait for each other
(uneven work) and whether a better split would win it back.

**Per-thread breakdown** (`gemm_thread_benchmark sizes=2048 parallel=4,5 pool=1 pin=1 rounds=7`,
2026-12-05). Waiting is wall time minus the packing and kernel time of the average thread:

| Threads | GFLOP/s, back to back | Kernel per thread | Packing | Waiting |
|---|---|---|---|---|
| 6 (unpinned) | 590 | 27.0 ms | 1.3 ms | 3.5% |
| 12 | 1110 | 13.8 ms | 0.9 ms | 3.3% |
| 24, strategy 5 | 1132 | 13.1 ms | 1.1 ms | 2.2% |

- **The threads hardly wait: 2-5%.** The 14% in uProf is not uneven work. The most likely
  explanation is that uProf counted the spinning between the calls of its loop, and the second
  thread of a core spinning beside its working sibling. A better split could win at most about 3%.
- **One outlier,** strategy 4 on 24 threads (31% warm, 52% cold, 997 GFLOP/s), did not appear for
  strategy 5 or in the unpinned run. Probably one noisy sample.

**Calls after idle time were the real loss.** These are the same calls after 5 ms of idle:

| Threads | Back to back | After 5 ms idle | Kernel per thread after idle |
|---|---|---|---|
| 12 | 1110 | 873 (-21%) | 13.8 -> 16.8 ms |
| 24 | 1132 | 695-736 (-35 to -39%) | 13.1 -> 21.9 ms |

The kernel itself runs slower after idle; the threads do not wait more.

**The cause: the pool's workers slept, and their cores went idle.** Workers spun for 2 ms after a
call, then slept (section 22, never tuned). With a 10 ms spin the slowdown disappears completely:
12 threads 854 -> 1108, 24 threads 728 -> 1140.

A new program, `pool_spin_benchmark`, models a program's loop: a product, then something else, for
several spin values. The product is 2048³ at 24 threads, through `mf::matmul`, in GFLOP/s.

| Between products | Spin 2 ms | 10 ms | 50 ms | 200 ms |
|---|---|---|---|---|
| nothing | 965 | 959 | 962 | 956 |
| relu + add over C (OpenMP ops) | 947 (4.47 ms) | 949 (4.42) | 952 (4.61) | 946 (4.89) |
| 1-20 ms of single-threaded work on the caller | 952-960 | 950-964 | 958-961 | 960-963 |
| idle ~10-14 ms (`sleep(1 ms)` on Windows) | **784-794** | 961-964 | 957-959 | 943-961 |
| idle ~29 ms | **885** | 942 | 959 | 950 |
| idle 60-110 ms | 957-960 | 945-954 | 950-957 | 953-958 |

- **The loss needs the whole machine to go idle.** Single-threaded work on the caller keeps it
  away even when the workers are asleep.
- **It only hits idle gaps of about 3-30 ms.** Longer gaps are fine even at 2 ms. This fits power
  states that cost most when a call lands while the chip is entering them. It is not the wake-up
  of the threads.
- **512 x 3072 x 768** showed no idle loss at either spin value.

**conv2d** (`conv2d_benchmark --pauses=1,3,10 --spin-us=2000` against `50000`, ResNet-18/50 shapes,
batch 1 and 32, 12 and 24 threads, two alternated runs). These runs used a build with an
uncommitted edit to `conv2d.cpp`; it was the same build for both spin values.

- **After a pause, up to 2x faster.** Forward at batch 32 after 10 ms idle went from 360-400 to
  800-890 GFLOP/s (layer1, layer3, conv1). Batch-1 backward after 3-10 ms idle went from 255-290
  to 550-570 (layer1).
- **Back to back at batch 1, 1.1-1.6x faster** on the layers whose call has several parallel steps
  (layer3 and layer4 forward: 396 -> 583, 314 -> 495). The gaps inside one call were long enough for
  the workers to sleep.
- **Nothing got clearly slower.** The worst cells were -2%, all batch-32 backward on 24 threads
  (345 against 354). One single -6% cell did not repeat.

**Change: the default spin is now 50 ms** (`thread_pool.cpp`; `set_pool_spin_us` still overrides
it). MKL and the OpenMP runtimes spin 200 ms by default. After the change, `gemm_thread_benchmark`
at 2048: 12 threads 1112 back to back, 1117 after idle; 24 threads 1150 and 1120. Before, after idle
was 873 and 695-736.

**What it costs.** After the last call, the team's workers keep their cores busy for 50 ms (they
give the core away every 20 microseconds). That is more power on a laptop between calls, and less
CPU for other programs in that window. Workers outside the last team still sleep at once, so a
smaller team does not run next to spinning workers.

**Found along the way: a fresh output buffer costs up to 3x.** `mf::matmul` on 512 x 3072 x 768
ran at 365 GFLOP/s, against 1158 for the kernel into a reused buffer. The kernel called directly:

| Product | Output reused | Output fresh from `new` |
|---|---|---|
| 512 x 3072 x 768 | 1158 | 398 |
| 2048³ | 1171 | 1042 |
| 64 x 512 x 784 (128 KB output) | 613 | 604 |

- Windows hands out large blocks fresh from the OS and takes them back on free. The 24 threads then
  page-fault into the new output at the same time, which costs about 4 ms on a 2 ms product.
- A single-threaded memset of the same 6 MB costs only 0.6 ms more when the memory is fresh, so it
  is the concurrent faults that cost.
- Every op that returns a large tensor pays this, not only matmul. The fix would be a CPU allocator
  that keeps freed large blocks for reuse. That changes how much memory the library holds, so it is
  an open item, not done. (Done in section 34.)

### 34. Freed large CPU buffers kept for reuse

**Why.** See the end of section 33. On Windows a large block comes fresh from the system on every
allocation, and the threads of a parallel kernel then page-fault into the new output at the same
time. Through `mf::matmul` this cost up to 3x.

**What.** `src/backends/cpu/buffer_cache.hpp/.cpp`, used by every CPU tensor (`CpuBuffer` in
`backend.cpp`):

- Blocks of 256 KB and up are rounded to a size class (at most 1/8 larger). When freed, they go
  into a list per class instead of back to the system.
- An allocation takes the most recently freed block of its class.
- The cache holds at most a limit: the smaller of 1 GB and a quarter of physical memory, or
  `MENSURFLOW_CPU_CACHE_MB` (0 turns it off). Past the limit, the least recently freed blocks
  go back first. `set_buffer_cache_limit` and `release_buffer_cache` change it at run time.
- Smaller blocks use the heap as before; the heap already reuses them.
- Reused memory is not cleared. `Tensor::empty` never promised cleared memory, and all tests pass.

**Measured** (2026-12-05, 5900X, 24 threads, `pool_spin_benchmark` through `mf::matmul`,
`MENSURFLOW_CPU_CACHE_MB=0` against the default, two alternated runs, GFLOP/s):

| Product | Cache off | Cache on |
|---|---|---|
| 512 x 3072 x 768 | 106-364 | 1196 (the kernel alone: 1158) |
| 2048³ | 914-961 | 1068-1161 |
| 256 x 4096 x 4096 | 754-768 | 1037-1046 |
| 64 x 512 x 784 (128 KB output, below the cache) | 673 | 669-673 |

The elementwise ops gain more than the product. In `relu` + `add` over the output, both outputs
are fresh too:

- 512 x 3072: 2.2-2.3 ms -> 0.31-0.34 ms (7x);
- 2048 x 2048: 4.7-5.1 ms -> 2.4 ms;
- 256 x 4096: 2.2 ms -> 0.39 ms.

Every op that returns a large tensor gains the same way. That includes conv, pooling and the
backward pass, though none of those has been timed through the API yet.

**Cost.** Up to the limit (1 GB on this machine) of freed memory stays with the process. A network
reuses the same few sizes, so in practice the cache holds about one step's worth of temporaries.

**Tests.** `buffer_cache_test`:

- reuse by size class, most recent block first;
- small blocks bypass the cache;
- the limit is kept, lowering it gives blocks back, and 0 turns the cache off;
- 6 threads allocating and freeing at once;
- a product repeated on recycled outputs gives identical results.

Built for macOS and Linux with Zig. Not timed on Linux, where glibc's allocator behaves
differently.

## Where we stand against OpenBLAS (Ryzen 9 5900X, latest run, default settings)

`matmul_openblas_benchmark 128 256 512 1024 2048 4096 8192`, OpenBLAS 0.3.34, after section 25
(n = 128 and 256 from the rerun after the caller-core fix), packed vs OpenBLAS:

| n | 1 | 2 | 4 | 8 | 12 | 16 | 24 threads |
|---|---|---|---|---|---|---|---|
| 128 | 1.30x | 1.74x | 3.23x | 5.48x | 4.86x | 4.83x | 5.56x |
| 256 | 1.16x | 1.25x | 1.47x | 2.51x | 4.09x | 4.75x | 6.49x |
| 512 | 1.08x | 1.14x | 1.14x | 1.43x | 1.75x | 2.07x | 1.96x |
| 1024 | 1.04x | 1.03x | 1.03x | 1.10x | 1.18x | 1.44x | 1.60x |
| 2048 | 1.02x | 1.01x | 1.01x | 1.02x | 1.87x | 1.47x | 1.85x |
| 4096 | 1.02x | 1.01x | 1.00x | 1.00x | 1.25x | 1.32x | 1.25x |
| 8192 | 1.01x | 1.02x | 1.02x | 1.02x | 1.21x | 1.38x | 1.05x |

Packed GFLOP/s in that run (the run after section 24 in brackets):

| n | 1 thread | 8 | 12 | 24 |
|---|---|---|---|---|
| 128 | 95 (95) | 279 (297) | 278 (296) | 279 (297) |
| 256 | 102 (102) | 556 (516) | 746 (593) | 743 (595) |
| 512 | 103 (105) | 711 (714) | 1044 (982) | 1040 (941) |
| 1024 | 105 (105) | 727 (705) | 1015 (968) | 1039 (1004) |
| 2048 | 106 (106) | 760 (771) | 1115 (1095) | 1175 (1136) |
| 4096 | 106 (107) | 793 (797) | 1158 (1163) | 1170 (1220) |
| 8192 | 107 | 822 | 1212 | 1214 |

At or above OpenBLAS in 49 of 49 combinations. n = 8192 is new (section 25 fixed its column split:
87 -> 107 GFLOP/s on one thread). Best: 1214 GFLOP/s at n = 8192 (91% of the chip's measured 1333).
For the shapes a network multiplies, see section 25.

The run after section 24 (before static tiles and fine rows), packed vs OpenBLAS:

| n | 1 | 2 | 4 | 8 | 12 | 16 | 24 threads |
|---|---|---|---|---|---|---|---|
| 128 | 1.30x | 1.77x | 3.42x | 5.18x | 5.94x | 5.17x | 5.17x |
| 256 | 1.16x | 1.18x | 1.44x | 2.32x | 3.17x | 3.83x | 5.24x |
| 512 | 1.10x | 1.14x | 1.15x | 1.44x | 1.66x | 1.87x | 1.97x |
| 1024 | 1.05x | 1.03x | 1.04x | 1.06x | 1.10x | 1.34x | 1.03x |
| 2048 | 1.03x | 1.02x | 1.01x | 1.01x | 1.79x | 1.37x | 1.52x |
| 4096 | 1.02x | 1.02x | 1.01x | 1.00x | 1.13x | 1.27x | 1.08x |

At or above OpenBLAS in 42 of 42 combinations (before that: 40); 1220 GFLOP/s at n = 4096 on 24
threads.

The run after section 21 (OpenMP region), packed vs OpenBLAS:

| n | 1 | 2 | 4 | 8 | 12 | 16 | 24 threads |
|---|---|---|---|---|---|---|---|
| 128 | 1.31x | 0.97x | 1.12x | 1.71x | 1.78x | 1.72x | 1.72x |
| 256 | 1.16x | 1.03x | 1.09x | 1.25x | 1.61x | 1.93x | 2.50x |
| 512 | 1.08x | 1.10x | 1.02x | 1.26x | 1.35x | 1.57x | 1.53x |
| 1024 | 1.04x | 1.03x | 1.04x | 1.06x | 1.08x | 2.29x | 1.45x |
| 2048 | 1.03x | 1.01x | 1.01x | 0.99x | 1.35x | 1.41x | 1.39x |
| 4096 | 1.01x | 1.02x | 1.02x | 1.00x | 1.22x | 1.26x | 1.05x |

Packed GFLOP/s in that run:

| n | 1 thread | 8 | 12 | 24 |
|---|---|---|---|---|
| 512 | 104 | 629 | 806 | 806 |
| 1024 | 105 | 706 | 942 | 974 |
| 2048 | 106 | 760 | 1050 | 1141 |
| 4096 | 106 | 800 | 1161 | 1213 |

At or above OpenBLAS in 40 of 42 combinations; the two below are 0.97x (n = 128, 2 threads) and 0.99x
(n = 2048, 8 threads), within noise. Best: 1213 GFLOP/s at n = 4096 on 24 threads (91% of the chip's measured
1333) and 1141 at n = 2048 (86%).

The earlier run after sections 16-18, packed vs OpenBLAS:

| n | 1 | 2 | 4 | 8 | 12 | 16 | 24 threads |
|---|---|---|---|---|---|---|---|
| 128 | 1.32x | 0.96x | 1.15x | 1.97x | 1.74x | 1.78x | 1.73x |
| 256 | 1.16x | 1.04x | 1.11x | 1.39x | 1.73x | 1.90x | 2.67x |
| 512 | 1.07x | 1.10x | 1.07x | 1.26x | 1.37x | 1.59x | 1.85x |
| 1024 | 1.04x | 1.04x | 1.04x | 1.05x | 1.03x | 1.74x | 1.02x |
| 2048 | 1.03x | 1.01x | 1.01x | 0.98x | 1.44x | 1.40x | 1.81x |
| 4096 | 1.01x | 1.01x | 1.01x | 1.00x | 1.20x | 1.28x | 1.05x |

At or above OpenBLAS in 40 of 42 combinations; the two below, 0.96x (n = 128, 2 threads) and 0.98x
(n = 2048, 8 threads), are within noise. Before sections 16-18 it was 26 of 30 up to n = 2048, with n = 512
at 4 threads (0.96x) and n = 2048 at 4 and 8 threads (0.97x, 0.95x) behind. As before, OpenBLAS's 12-24
thread medians vary a lot between runs (n = 2048, 12 threads: 15.7 to 34.4 ms per call within this run),
so the large ratios there say more about OpenBLAS's instability than about our speed.

A repeat after section 20 (same defaults, new build) gave 41 of 42 at or above OpenBLAS (only n = 128 on
2 threads, 0.96x); n = 2048 on 8 threads came out at 1.00x. Packed GFLOP/s in that run: 1066 / 1136 at
n = 2048 on 12 / 24 threads, 1139 / 1202 at n = 4096; one thread 105.8 (n = 2048) and 106.3 (n = 4096).

Absolute GFLOP/s of the packed kernel in that run:

| n | 1 thread | 8 | 12 | 24 |
|---|---|---|---|---|
| 512 | 104 | 639 | 807 | 812 |
| 1024 | 105 | 697 | 925 | 949 |
| 2048 | 106 | 750 | 1035 | 1131 |
| 4096 | 106 | 792 | 1145 | 1184 |

Best: 1131 GFLOP/s at n = 2048 on 24 threads (85% of the chip's measured 1333, before: 1094) and 1184 at
n = 4096 (89%, before: about 1142; up to 1228 back to back in the thread benchmark, 92%). One thread:
106 GFLOP/s (95% of the core's 112).

## Open items

| Item | Why |
|---|---|
| Threaded efficiency (85-89% of the 1333 GFLOP/s chip peak at n = 2048-4096; level with OpenBLAS at n = 2048 on 4-8 threads) | Overlapped packing and multi-panel `pack_b` are done (sections 16, 18). Left: the micro-kernel runs at about 94% of peak under 12 threads against 97% under 6, and 1.4-3% barrier wait remains |
| The slowdown of calls after idle time (sections 14, 16, 33) | Mostly fixed in section 33: the pool's workers now spin 50 ms instead of 2 ms, and 2048 after 5 ms idle is level with back to back. Left: idle gaps longer than 50 ms whose call lands in the bad window (not seen at 60-110 ms gaps); the size dependence of sections 14 and 16 (n = 2560-3072) has not been rechecked with the new spin. BIOS "DF C-states" off is still untested (the user's decision, it changes idle power) |
| Fresh output buffers (sections 33, 34) | Fixed on Windows by the buffer cache (section 34). Left: time conv and a whole training step through the API with and without it, and measure on Linux and macOS |
| Strategy 5 at n = 1024 | Much faster back to back (1054-1088) but erratic in the other modes; if the slowdown above is fixed, the chiplet split may pay off at larger sizes too |
| Linux timings and the i7 laptop | The Linux pinning code (sysfs topology, `pthread_setaffinity_np`) compiles and passes `affinity_test` and `gemm_packed_test` on the GitHub Ubuntu runner, but nothing has been timed on Linux; the i7 (4 cores, 8 threads, 256 KB L2) has no threaded measurements, and its small-L2 defaults are untested |
| Quiet-machine repeat runs | All numbers here are single runs; OpenBLAS at 24 threads varies by up to 40% |
| Use the prepacked B from the layers | `pack_b_f32` / `matmul_f32_prepacked` exist at the kernel level (section 26) but the tensor-level `matmul` does not use them. A dense layer in inference mode should own a `PackedB` of its weights and remake it when they change; in training the weights change every step, so there is nothing to gain |
| Small margins against AOCL-BLIS (section 28) | Logits 64 x 32000 x 768 is level (0.99x-1.01x), the weight gradient 4096 x 4096 x 256 is 1.04x and 8192 x 3072 x 768 is 1.03x. All three run at 84-89% of the chip's peak; the rest is packing before the single depth step and memory traffic |
| Large network shapes (section 29) | The 25 shapes stop at width 768 for transformers, 32000 columns and 12544 rows. Add the six proposed shapes (Llama 3 feed-forward, 8192-wide projection, GPT-2 logits, DeepBench's largest, depth 500000, batch-32 convolution) and time them against the three libraries |
| 2048 x 4096 x 512 on 12 threads | Seen at 695-849 GFLOP/s while neighbouring shapes reach 1100; not looked into |
| Repeat the reference comparison on a quiet machine, on other hardware, and with oneDNN, BLIS and LIBXSMM | Section 27 is one noisy run on one two-chiplet processor. Before any claim outside this machine: repeat runs, an EPYC and an Intel machine, the square-matrix table with MKL and AOCL-BLIS, and the libraries a framework actually calls for these shapes (oneDNN) |
| 2 to 5 rows | 2 to 5 rows fill only part of the 6 rows of the tile (4 x 512 x 784: 31 GFLOP/s on one thread). A multi-row version of `row_times_matrix` would help. Narrow outputs (n below 16) are done (section 28), except with an A that is not contiguous along the depth |
| Thread count for small products | Now 256K multiply-adds per thread, at most half the B panels below 4M, one chiplet split from 4M, caller pinned from 12M. These limits were set on a handful of shapes each; cubes of 96-200 and depths of 8-32 are still uneven (160 x 160 x 160: 286-378 on 12 threads, 315 on 4) |
| ARM after the first M3 Pro run (section 32) | NEON one-row and narrow paths are written but not timed. Next on the M3: rerun the shapes benchmark plugged in (with the new warm-up) to confirm the small-product numbers, then NEON packers (A in 8-row, B in 12-column panels). Block sizes and the P/E split showed no gain in the tuner. AVX-512 still needs a rented machine (Zen 4/5 or a Xeon), a 12-row A packer, and a comparison against `MENSURFLOW_GEMM_NO_AVX512=1` |
| Thread counts for narrow and small products (section 31) | One row is done (section 32). Left: the 10-class head (the tuner found 1.48x with 6-12 threads; the narrow path needs `m / 32`) and batch 16-32 (1.10-1.20x). Check by alternated A/B with `shape=`, then loosen `m / 32` and `min_macs_per_thread`. Recheck the 1.73x of 784 x 512 x 16 on 24 threads, probably a noisy default. Maybe add the layout of the operands to the tuner's key. The one-row speed is bimodal (B in the L2s or not, section 32) |
| Fuse alpha and beta into the kernel (probably another time) | `gemm` applies alpha and beta as separate elementwise passes over C (`mul`, `scal`, `add`, each a full read and write plus a temporary). Fusing them into the micro-kernel's C update (scale the accumulators by alpha, add beta times the old C when storing) would remove those passes and temporaries. Estimated cost of the passes at n = 2048 (not measured): about 4 ms on top of a 16 ms product with both alpha and beta, about 1 ms with alpha only, and several times the product when k is small. It only matters for `gemm` calls with alpha other than 1 or beta other than 0; `matmul` and the backward pass are unaffected. Decided to postpone until such calls are on a hot path; measure `gemm` against `matmul` first |

## Files

| File | Role |
|---|---|
| `src/backends/cpu/ops/gemm/gemm_packed.hpp`, `.cpp` | The kernel, packing, threading, CPU detection and block sizes |
| `src/backends/cpu/ops/gemm/gemm_kernel_avx512.hpp` | The 12 x 32 AVX-512 micro-kernel (section 30) |
| `src/backends/cpu/ops/gemm/gemm_kernel_neon.hpp` | The 8 x 12 NEON micro-kernel for 64-bit ARM (section 30) |
| `src/backends/cpu/ops/gemm/gemm_special_neon.hpp` | NEON one-row and narrow-output paths (section 32) |
| `docs/benchmarks/bakir-m3pro-2026-12-02.md` | First M3 Pro run: old vs NEON vs OpenBLAS vs Accelerate, tuner summary |
| `src/backends/cpu/backend.cpp` | Selects the packed kernel for `matmul` |
| `src/backends/cpu/ops/gemm/gemm_pack.hpp` | Scalar and AVX2 packing, including the strided layouts |
| `src/ops/blas.cpp`, `src/backends/cpu/backend.cpp` | `matmul` passes strided CPU views on without a copy |
| `tests/ops/gemm_packed_test.cpp` | Correctness tests |
| `tests/ops/gemm_pack_test.cpp` | Packers against the scalar reference, with guard words |
| `benchmarks/blas/gemm_pack_benchmark.cpp` | Packing speed, scalar vs AVX2 |
| `benchmarks/blas/gemm_kernel_benchmark.cpp` | The micro-kernel variants alone (one thread, panels in cache), % of the core peak |
| `benchmarks/blas/matmul_openblas_benchmark.cpp` | Comparison against OpenBLAS |
| `benchmarks/blas/gemm_tune_benchmark.cpp` | Block-size sweep |
| `benchmarks/blas/gemm_stride_benchmark.cpp` | Transposed operands copied first vs read in place; row-stride sweep |
| `benchmarks/blas/fma_peak_benchmark.cpp` | Register-only FMA throughput: the real per-core and per-chip peak; `ramp` shows the effect of thread placement |
| `benchmarks/blas/gemm_thread_benchmark.cpp` | Compares parallelization strategies, pinning, loop order and tile size, with the time split per thread |
| `src/backends/cpu/affinity.hpp`, `.cpp` | CPU topology, L3 cache domains (`core_cache_domain`) and thread pinning |
| `src/backends/cpu/threads.hpp` | Adds parallel-region, worksharing-loop and barrier macros, thread index, wall clock |
| `tests/core/affinity_test.cpp` | Pinning restricts, wraps, and restores the original affinity |
| `src/backends/cpu/thread_pool.hpp`, `.cpp` | The thread pool of strategies 4 and 5: spinning then sleeping workers, a spin barrier |
| `tests/core/thread_pool_test.cpp` | Teams of every size, barriers, sleeping workers, nested and concurrent callers |
| `benchmarks/blas/reference_blas.hpp` | Loads MKL and AOCL-BLIS at run time for the shapes benchmark (they cannot be linked next to OpenBLAS) |
| `benchmarks/blas/gemm_shapes_openblas_benchmark.cpp` | 25 neural-network shaped products against OpenBLAS, MKL and AOCL-BLIS; `shape=m,n,k` for any other, `prepack=1` for B packed once, and every blocking setting as an option |
| `benchmarks/blas/gemm_shapes_tune_benchmark.cpp`, `gemm_shapes.hpp` | The auto-tuner on the 25 shapes (section 31); the shared shape list |
| `docs/benchmarks/tuning/` | The tuner's results files, one per machine and date |
| `benchmarks/blas/thread_pool_benchmark.cpp` | What a pool team costs: an empty call, a barrier, a call with fixed work, per team size |
| `src/backends/cpu/buffer_cache.hpp`, `.cpp` | Freed large CPU buffers kept for reuse (section 34); test `tests/core/buffer_cache_test.cpp` |
| `benchmarks/blas/pool_spin_benchmark.cpp` | A product followed by elementwise ops, caller work or idle time, per pool spin value (section 33) |
| `CMakeLists.txt`, `docs/BENCHMARKING.md` | Build options and how to run the comparison |

## Design references

BLIS's Haswell sgemm configuration (6x16 tile, MC 168, KC 256, NC 4080), the `salykova/sgemm.c` write-up
(16x6 tile, zero-padded packing, masked edge stores, threading over the two loops around the
micro-kernel) and the Hadjis AVX2 tutorial.
