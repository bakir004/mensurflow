# Six large network shapes in ms: Asja, Ryzen 9 5900X, 2026-12-05

The shapes proposed in docs/MATMUL_OPTIMIZATION.md section 29. `gemm_shapes_openblas_benchmark threads=12,24 rounds=3 api=1 shape=512,14336,4096,512,8192,8192,256,50257,768,7680,48000,2560,512,8,500000,100352,64,576`, run 3 times back to back (main at `f262f52`). Avast shields off, PC kept awake. Each library at its better thread count (12 or 24); every cell is the median of the 3 runs. No 1-thread column (the largest shape would take about 18 s per call).

Summary per run (geometric mean, ours / that library): OpenBLAS 1.35-1.39x, MKL 2.22-2.26x, AOCL-BLIS 1.14-1.16x, fastest of the three 1.13-1.16x; ahead on 5 of 6 shapes in every run.

| Shape | m × n × k | Ours | Through mf::matmul | Fastest other | Its time | Ours vs fastest | Ours at 12 / 24 threads |
|---|---|---|---|---|---|---|---|
| Llama 3 8B feed-forward | 512 × 14336 × 4096 | 52.1 ms | 52.2 ms | AOCL-BLIS | 59.8 ms | 1.15× faster | 1154 / 1151 GFLOP/s |
| 70B-class attention projection | 512 × 8192 × 8192 | 62.0 ms | 62.0 ms | AOCL-BLIS | 59.7 ms | 1.04× slower | 1109 / 1049 GFLOP/s |
| GPT-2 logits | 256 × 50257 × 768 | 17.9 ms | 17.9 ms | AOCL-BLIS | 24.6 ms | 1.37× faster | 1074 / 1101 GFLOP/s |
| DeepBench largest | 7680 × 48000 × 2560 | 1522.1 ms | 1634.1 ms | OpenBLAS | 1574.2 ms | 1.03× faster | 1193 / 1240 GFLOP/s |
| very deep, 8 columns | 512 × 8 × 500000 | 25.4 ms | 25.6 ms | OpenBLAS | 27.1 ms | 1.07× faster | 161 / 148 GFLOP/s |
| conv im2col, batch 32 | 100352 × 64 × 576 | 7.93 ms | 7.92 ms | AOCL-BLIS | 10.4 ms | 1.31× faster | 933 / 874 GFLOP/s |

- 512 x 8192 x 8192: AOCL-BLIS is ahead in all three runs (0.96-0.97x), OpenBLAS in two (0.97-0.98x). Our best is on 12 threads (1109 GFLOP/s); on 24 we drop to 1047-1049 while AOCL-BLIS and OpenBLAS gain (1138-1153). Open: why the second hardware thread hurts us on this shape.

- 7680 x 48000 x 2560 through mf::matmul is 7% slower than the kernel: its 1.47 GB output is larger than the 1 GB buffer cache, so every call gets fresh pages (section 34).



## Raw output

### Run 1

```text
=== Neural-network shaped products C[m,n] = A[m,k] * B[k,n] vs reference BLAS, float32 ===
cpu: AMD Ryzen 9 5900X 12-Core Processor | hardware threads: 24 | OpenMP threads: 24
compiler: msvc 1951 | OpenMP: yes (2.0) | AVX2: yes | build: Release
timing: 1 warm-up call(s), median of 7 samples (3 if a call takes over 0.2 s), each sample at least 2 ms
for comparable numbers: plugged in, High performance power plan, other programs closed, run twice
OpenBLAS: OpenBLAS 0.3.34 DYNAMIC_ARCH NO_AFFINITY Zen MAX_THREADS=64, core Zen
MKL: Intel(R) oneAPI Math Kernel Library Version 2026.2-Product Build 20260915 for Intel(R) 64 architecture applications, kernels mkl_def.3.dll
AOCL-BLIS: AOCL-BLAS 5.2.0 Build 20260104, configuration zen3
api: mensurflow::matmul on tensors (new output tensor per call)
before each library's timing: 300 ms pause, then 0 ms of calls (settle=, warm=)
GFLOP/s are medians over 3 rounds; * = best thread count of that library; /name = ours* / theirs* (above 1.00: we are faster)

shape                                   m      n      k pool |  our12  obl12  mkl12 aocl12  api12 |  our24  obl24  mkl24 aocl24  api24 |   our*   obl*   mkl*  aocl*   api* |   /obl   /mkl  /aocl   /api
custom                                512  14336   4096    1 |   1153    816    648    960   1149 |   1135    889    635   1053   1149 |   1153    889    648   1053   1149 |   1.30   1.78   1.09   1.00
custom                                512   8192   8192    1 |   1109    909    828    973   1106 |   1049   1042    846   1138   1047 |   1109   1042    846   1138   1106 |   1.07   1.31   0.97   1.00
custom                                256  50257    768    1 |   1075    749    369    736   1073 |   1099    729    361    797   1100 |   1099    749    369    797   1100 |   1.47   2.98   1.38   1.00
custom                               7680  48000   2560    1 |   1193   1112    797   1115   1108 |   1239   1199    793   1165   1165 |   1239   1199    797   1165   1165 |   1.03   1.55   1.06   1.06
custom                                512      8 500000    1 |    158    150     56    147    160 |    148    150     56    150    147 |    158    150     56    150    160 |   1.05   2.81   1.06   0.99
custom                             100352     64    576    1 |    933    275    211    713    934 |    875    288    213    677    882 |    933    288    213    713    934 |   3.24   4.38   1.31   1.00

best-vs-best (ours* / theirs*):
  obl                    geometric mean 1.388, lowest 1.03, we are faster on 6 of 6 shapes
  mkl                    geometric mean 2.259, lowest 1.31, we are faster on 6 of 6 shapes
  aocl                   geometric mean 1.137, lowest 0.97, we are faster on 5 of 6 shapes
  api                    geometric mean 1.010, lowest 0.99, we are faster on 3 of 6 shapes
  fastest of the above   geometric mean 1.131, lowest 0.97, we are faster on 5 of 6 shapes
```

### Run 2

```text
=== Neural-network shaped products C[m,n] = A[m,k] * B[k,n] vs reference BLAS, float32 ===
cpu: AMD Ryzen 9 5900X 12-Core Processor | hardware threads: 24 | OpenMP threads: 24
compiler: msvc 1951 | OpenMP: yes (2.0) | AVX2: yes | build: Release
timing: 1 warm-up call(s), median of 7 samples (3 if a call takes over 0.2 s), each sample at least 2 ms
for comparable numbers: plugged in, High performance power plan, other programs closed, run twice
OpenBLAS: OpenBLAS 0.3.34 DYNAMIC_ARCH NO_AFFINITY Zen MAX_THREADS=64, core Zen
MKL: Intel(R) oneAPI Math Kernel Library Version 2026.2-Product Build 20260915 for Intel(R) 64 architecture applications, kernels mkl_def.3.dll
AOCL-BLIS: AOCL-BLAS 5.2.0 Build 20260104, configuration zen3
api: mensurflow::matmul on tensors (new output tensor per call)
before each library's timing: 300 ms pause, then 0 ms of calls (settle=, warm=)
GFLOP/s are medians over 3 rounds; * = best thread count of that library; /name = ours* / theirs* (above 1.00: we are faster)

shape                                   m      n      k pool |  our12  obl12  mkl12 aocl12  api12 |  our24  obl24  mkl24 aocl24  api24 |   our*   obl*   mkl*  aocl*   api* |   /obl   /mkl  /aocl   /api
custom                                512  14336   4096    1 |   1154    874    672   1006   1151 |   1151    903    682    892   1149 |   1154    903    682   1006   1151 |   1.28   1.69   1.15   1.00
custom                                512   8192   8192    1 |   1108   1008    876   1037   1108 |   1047   1130    871   1151   1057 |   1108   1130    876   1151   1108 |   0.98   1.26   0.96   1.00
custom                                256  50257    768    1 |   1074    804    382    667   1074 |   1106    729    381    799   1105 |   1106    804    382    799   1105 |   1.38   2.89   1.38   1.00
custom                               7680  48000   2560    1 |   1193   1102    796   1117   1113 |   1245   1199    796   1168   1153 |   1245   1199    796   1168   1153 |   1.04   1.56   1.07   1.08
custom                                512      8 500000    1 |    161    151     57    150    161 |    148    150     57    150    147 |    161    151     57    150    161 |   1.07   2.84   1.08   1.00
custom                             100352     64    576    1 |    944    283    214    562    922 |    874    296    209    664    854 |    944    296    214    664    922 |   3.19   4.41   1.42   1.02

best-vs-best (ours* / theirs*):
  obl                    geometric mean 1.352, lowest 0.98, we are faster on 5 of 6 shapes
  mkl                    geometric mean 2.224, lowest 1.26, we are faster on 6 of 6 shapes
  aocl                   geometric mean 1.164, lowest 0.96, we are faster on 5 of 6 shapes
  api                    geometric mean 1.018, lowest 1.00, we are faster on 5 of 6 shapes
  fastest of the above   geometric mean 1.157, lowest 0.96, we are faster on 5 of 6 shapes
```

### Run 3

```text
=== Neural-network shaped products C[m,n] = A[m,k] * B[k,n] vs reference BLAS, float32 ===
cpu: AMD Ryzen 9 5900X 12-Core Processor | hardware threads: 24 | OpenMP threads: 24
compiler: msvc 1951 | OpenMP: yes (2.0) | AVX2: yes | build: Release
timing: 1 warm-up call(s), median of 7 samples (3 if a call takes over 0.2 s), each sample at least 2 ms
for comparable numbers: plugged in, High performance power plan, other programs closed, run twice
OpenBLAS: OpenBLAS 0.3.34 DYNAMIC_ARCH NO_AFFINITY Zen MAX_THREADS=64, core Zen
MKL: Intel(R) oneAPI Math Kernel Library Version 2026.2-Product Build 20260915 for Intel(R) 64 architecture applications, kernels mkl_def.3.dll
AOCL-BLIS: AOCL-BLAS 5.2.0 Build 20260104, configuration zen3
api: mensurflow::matmul on tensors (new output tensor per call)
before each library's timing: 300 ms pause, then 0 ms of calls (settle=, warm=)
GFLOP/s are medians over 3 rounds; * = best thread count of that library; /name = ours* / theirs* (above 1.00: we are faster)

shape                                   m      n      k pool |  our12  obl12  mkl12 aocl12  api12 |  our24  obl24  mkl24 aocl24  api24 |   our*   obl*   mkl*  aocl*   api* |   /obl   /mkl  /aocl   /api
custom                                512  14336   4096    1 |   1156    854    674    934   1150 |   1157    896    682    887   1153 |   1157    896    682    934   1153 |   1.29   1.70   1.24   1.00
custom                                512   8192   8192    1 |   1109    999    869    985   1113 |   1049   1144    847   1153   1052 |   1109   1144    869   1153   1113 |   0.97   1.28   0.96   1.00
custom                                256  50257    768    1 |   1070    738    358    771   1075 |   1101    725    363    802   1105 |   1101    738    363    802   1105 |   1.49   3.03   1.37   1.00
custom                               7680  48000   2560    1 |   1195   1106    795   1123   1115 |   1240   1204    795   1175   1155 |   1240   1204    795   1175   1155 |   1.03   1.56   1.06   1.07
custom                                512      8 500000    1 |    162    147     56    149    159 |    148    151     56    150    148 |    162    151     56    150    159 |   1.07   2.87   1.08   1.02
custom                             100352     64    576    1 |    913    284    207    729    944 |    818    301    217    644    815 |    913    301    217    729    944 |   3.03   4.21   1.25   0.97

best-vs-best (ours* / theirs*):
  obl                    geometric mean 1.357, lowest 0.97, we are faster on 5 of 6 shapes
  mkl                    geometric mean 2.231, lowest 1.28, we are faster on 6 of 6 shapes
  aocl                   geometric mean 1.151, lowest 0.96, we are faster on 5 of 6 shapes
  api                    geometric mean 1.008, lowest 0.97, we are faster on 3 of 6 shapes
  fastest of the above   geometric mean 1.146, lowest 0.96, we are faster on 5 of 6 shapes
```
