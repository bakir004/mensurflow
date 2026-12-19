# Shapes benchmark in ms: Asja, Ryzen 9 5900X, 2026-12-05

`gemm_shapes_openblas_benchmark threads=1,12,24 rounds=3 api=1`, run 3 times back to back (main at `d419b7d`: pool spin 50 ms, buffer cache). Avast shields off, PC kept awake, nothing else running. Each library at its best thread count (1, 12 or 24); every cell is the median of the 3 runs (each run itself a median over 3 alternated rounds). "Ours" is the kernel into a reused output, as the libraries are called; "through mf::matmul" is the tensor API with a new output tensor every call. Libraries: OpenBLAS 0.3.34, MKL 2026.2, AOCL-BLAS 5.2.0.

Summary per run (geometric mean of ours / that library, best thread counts): OpenBLAS 2.09-2.12x, MKL 2.60-2.66x, AOCL-BLIS 1.47-1.49x, fastest of the three on each shape 1.36-1.42x; ahead on 25 of 25 shapes against each library in every run.

| # | Shape | m × n × k | Ours | Ours through mf::matmul | Fastest other | That library's time | Ours / fastest | Spread of ours over 3 runs |
|---|---|---|---|---|---|---|---|---|
| 1 | mlp 784->512, batch 1 | 1 × 512 × 784 | 16.1 µs | 7.3 µs | AOCL-BLIS | 21.7 µs | 1.35× faster | 10.2% |
| 2 | mlp 784->512, batch 16 | 16 × 512 × 784 | 31.6 µs | 32.5 µs | AOCL-BLIS | 58.9 µs | 1.86× faster | 0.0% |
| 3 | mlp 784->512, batch 64 | 64 × 512 × 784 | 72.4 µs | 74.2 µs | AOCL-BLIS | 140 µs | 1.94× faster | 0.3% |
| 4 | mlp 784->512, batch 256 | 256 × 512 × 784 | 208 µs | 208 µs | OpenBLAS | 351 µs | 1.69× faster | 0.4% |
| 5 | mlp 512->10, batch 64 | 64 × 10 × 512 | 8.9 µs | 10.4 µs | AOCL-BLIS | 10.9 µs | 1.23× faster | 1.4% |
| 6 | mlp 4096->4096, batch 32 | 32 × 4096 × 4096 | 1.77 ms | 1.64 ms | AOCL-BLIS | 2.27 ms | 1.28× faster | 3.0% |
| 7 | mlp 4096->4096, batch 256 | 256 × 4096 × 4096 | 8.23 ms | 7.92 ms | OpenBLAS | 9.06 ms | 1.10× faster | 0.3% |
| 8 | transformer 768->768, 128 tok | 128 × 768 × 768 | 156 µs | 156 µs | AOCL-BLIS | 249 µs | 1.59× faster | 0.6% |
| 9 | transformer 768->768, 2048 tok | 2048 × 768 × 768 | 2.20 ms | 2.18 ms | OpenBLAS | 2.66 ms | 1.21× faster | 0.4% |
| 10 | transformer 768->3072, 512 tok | 512 × 3072 × 768 | 2.12 ms | 2.03 ms | OpenBLAS | 2.72 ms | 1.28× faster | 9.4% |
| 11 | transformer 3072->768, 512 tok | 512 × 768 × 3072 | 2.21 ms | 2.20 ms | OpenBLAS | 2.56 ms | 1.16× faster | 1.6% |
| 12 | transformer 768->3072, 8192 tok | 8192 × 3072 × 768 | 32.3 ms | 32.5 ms | AOCL-BLIS | 33.6 ms | 1.04× faster | 0.6% |
| 13 | attention scores 128x128, d 64 | 128 × 128 × 64 | 9.2 µs | 11.1 µs | AOCL-BLIS | 21.4 µs | 2.32× faster | 2.2% |
| 14 | logits 768->32000, batch 64 | 64 × 32000 × 768 | 3.83 ms | 3.48 ms | AOCL-BLIS | 5.07 ms | 1.32× faster | 2.0% |
| 15 | conv im2col 3136 px, 576->64 | 3136 × 64 × 576 | 215 µs | 218 µs | AOCL-BLIS | 267 µs | 1.25× faster | 1.2% |
| 16 | conv im2col 784 px, 1152->128 | 784 × 128 × 1152 | 229 µs | 231 µs | AOCL-BLIS | 246 µs | 1.07× faster | 1.2% |
| 17 | conv im2col 196 px, 2304->256 | 196 × 256 × 2304 | 242 µs | 245 µs | AOCL-BLIS | 348 µs | 1.44× faster | 0.2% |
| 18 | conv im2col 12544 px, 147->64 | 12544 × 64 × 147 | 222 µs | 228 µs | AOCL-BLIS | 233 µs | 1.05× faster | 0.7% |
| 19 | weight grad 768x3072, batch 64 | 768 × 3072 × 64 | 302 µs | 290 µs | AOCL-BLIS | 422 µs | 1.40× faster | 1.4% |
| 20 | weight grad 4096x4096, batch 256 | 4096 × 4096 × 256 | 7.38 ms | 7.39 ms | AOCL-BLIS | 9.03 ms | 1.22× faster | 0.3% |
| 21 | weight grad 784x512, batch 16 | 784 × 512 × 16 | 23.7 µs | 26.5 µs | AOCL-BLIS | 66.6 µs | 2.81× faster | 0.6% |
| 22 | input grad 784<-512, batch 64 | 64 × 784 × 512 | 66.7 µs | 69.9 µs | AOCL-BLIS | 108 µs | 1.62× faster | 0.5% |
| 23 | input grad 4096<-4096, batch 256 | 256 × 4096 × 4096 | 7.59 ms | 7.55 ms | OpenBLAS | 8.84 ms | 1.16× faster | 0.1% |
| 24 | input grad 768<-3072, 512 tok | 512 × 768 × 3072 | 2.22 ms | 2.19 ms | OpenBLAS | 2.53 ms | 1.14× faster | 0.5% |
| 25 | input grad 3072<-768, 512 tok | 512 × 3072 × 768 | 1.99 ms | 1.98 ms | OpenBLAS | 2.71 ms | 1.36× faster | 0.9% |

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

shape                                   m      n      k pool |   our1   obl1   mkl1  aocl1   api1 |  our12  obl12  mkl12 aocl12  api12 |  our24  obl24  mkl24 aocl24  api24 |   our*   obl*   mkl*  aocl*   api* |   /obl   /mkl  /aocl   /api
mlp 784->512, batch 1                   1    512    784    1 |     39      3     25     37     36 |     46      3     25     37    104 |     50      3     25     37     92 |     50      3     25     37    104 |  16.41   1.98   1.35   0.48
mlp 784->512, batch 16                 16    512    784    1 |     66     38     70     77     67 |    406     78    112    212    389 |    403     35    112    183    391 |    406     78    112    212    391 |   5.23   3.61   1.91   1.04
mlp 784->512, batch 64                 64    512    784    1 |     92     72     95     67     92 |    711    235    274    366    692 |    709    129    277    356    689 |    711    235    277    366    692 |   3.02   2.56   1.94   1.03
mlp 784->512, batch 256               256    512    784    1 |    102     93    102    102    103 |    985    591    470    427    993 |    987    366    478    647    991 |    987    591    478    647    993 |   1.67   2.06   1.52   0.99
mlp 512->10, batch 64                  64     10    512    1 |     73     32     16     61     63 |     73     32      9     22     63 |     74     32      9     14     63 |     74     32     16     61     63 |   2.30   4.60   1.20   1.18
mlp 4096->4096, batch 32               32   4096   4096    1 |     69     56     65     38     70 |    608    386    241    308    662 |    614    396    249    472    662 |    614    396    249    472    662 |   1.55   2.46   1.30   0.93
mlp 4096->4096, batch 256             256   4096   4096    1 |    102     95     97     95    103 |   1044    948    530    389   1085 |   1010    903    505    593   1057 |   1044    948    530    593   1085 |   1.10   1.97   1.76   0.96
transformer 768->768, 128 tok         128    768    768    1 |     97     85    101     76     99 |    963    442    414    503    967 |    966    290    415    609    966 |    966    442    415    609    967 |   2.19   2.33   1.59   1.00
transformer 768->768, 2048 tok       2048    768    768    1 |    107    102    105    105    107 |   1047    752    334    605   1098 |   1102    402    298    505   1107 |   1102    752    334    605   1107 |   1.47   3.30   1.82   1.00
transformer 768->3072, 512 tok        512   3072    768    1 |    106     99    101     99    105 |   1130    887    424    761   1165 |   1149    508    425    581   1190 |   1149    887    425    761   1190 |   1.30   2.70   1.51   0.97
transformer 3072->768, 512 tok        512    768   3072    1 |    105    100    105    102    105 |   1091    869    569    564   1096 |   1064    943    600    941   1070 |   1091    943    600    941   1096 |   1.16   1.82   1.16   1.00
transformer 768->3072, 8192 tok      8192   3072    768    1 |    107    103     90    102    108 |   1195    886    699   1109   1188 |   1190   1034    696   1149   1191 |   1195   1034    699   1149   1191 |   1.16   1.71   1.04   1.00
attention scores 128x128, d 64        128    128     64    1 |     88     65     94     98     82 |    227     52     29     66    191 |    226     52     29     44    191 |    227     65     94     98    191 |   3.47   2.40   2.30   1.18
logits 768->32000, batch 64            64  32000    768    1 |     86     73     82     67     86 |    746    388    161    483    850 |    806    332    158    588    895 |    806    388    161    588    895 |   2.08   5.02   1.37   0.90
conv im2col 3136 px, 576->64         3136     64    576    1 |     98     84     97     80     98 |   1080    601    387    608   1063 |   1077    448    393    865   1066 |   1080    601    393    865   1066 |   1.80   2.75   1.25   1.01
conv im2col 784 px, 1152->128         784    128   1152    1 |    100     92    102     99    100 |   1016    530    471    668   1001 |   1013    441    490    975    998 |   1016    530    490    975   1001 |   1.92   2.07   1.04   1.01
conv im2col 196 px, 2304->256         196    256   2304    1 |    100     89    102     74     99 |    957    494    468    525    948 |    955    394    462    656    947 |    957    494    468    656    948 |   1.94   2.05   1.46   1.01
conv im2col 12544 px, 147->64       12544     64    147    1 |     95     79     96    103     96 |    922    560    366    654    917 |   1063    459    359   1011   1050 |   1063    560    366   1011   1050 |   1.90   2.91   1.05   1.01
weight grad 768x3072, batch 64        768   3072     64    1 |     98     80     91     62     98 |    937    443    371    416    966 |   1000    282    374    723   1046 |   1000    443    374    723   1046 |   2.26   2.67   1.38   0.96
weight grad 4096x4096, batch 256     4096   4096    256    1 |    105     99     76    100    105 |   1151    780    564    667   1162 |   1164    801    561    951   1163 |   1164    801    564    951   1163 |   1.45   2.07   1.22   1.00
weight grad 784x512, batch 16         784    512     16    1 |     78     45     61     72     78 |    467     69     96    197    484 |    541     42     97    142    491 |    541     69     97    197    491 |   7.84   5.55   2.74   1.10
input grad 784<-512, batch 64          64    784    512    1 |     95     72     95     97     95 |    770    256    260    440    733 |    769    134    255    499    739 |    770    256    260    499    739 |   3.01   2.96   1.54   1.04
input grad 4096<-4096, batch 256      256   4096   4096    1 |    102     94     99     86    103 |   1132    967    440    655   1130 |   1061    943    510    520   1056 |   1132    967    510    655   1130 |   1.17   2.22   1.73   1.00
input grad 768<-3072, 512 tok         512    768   3072    1 |    105     99    103    102    105 |   1094    875    401    562   1108 |   1071    955    551    936   1071 |   1094    955    551    936   1108 |   1.14   1.98   1.17   0.99
input grad 3072<-768, 512 tok         512   3072    768    1 |    107     99    103    101    107 |   1163    880    279    821   1193 |   1215    424    272    366   1221 |   1215    880    279    821   1221 |   1.38   4.36   1.48   0.99

best-vs-best (ours* / theirs*):
  obl                    geometric mean 2.107, lowest 1.10, we are faster on 25 of 25 shapes
  mkl                    geometric mean 2.652, lowest 1.71, we are faster on 25 of 25 shapes
  aocl                   geometric mean 1.469, lowest 1.04, we are faster on 25 of 25 shapes
  api                    geometric mean 0.981, lowest 0.48, we are faster on 13 of 25 shapes
  fastest of the above   geometric mean 1.393, lowest 1.04, we are faster on 25 of 25 shapes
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

shape                                   m      n      k pool |   our1   obl1   mkl1  aocl1   api1 |  our12  obl12  mkl12 aocl12  api12 |  our24  obl24  mkl24 aocl24  api24 |   our*   obl*   mkl*  aocl*   api* |   /obl   /mkl  /aocl   /api
mlp 784->512, batch 1                   1    512    784    1 |     39      3     25     36     35 |     49      3     25     37    110 |     48      3     25     37     97 |     49      3     25     37    110 |  15.80   1.92   1.33   0.44
mlp 784->512, batch 16                 16    512    784    1 |     66     38     71     76     66 |    402     77    113    221    394 |    406     35    112    184    398 |    406     77    113    221    398 |   5.25   3.58   1.84   1.02
mlp 784->512, batch 64                 64    512    784    1 |     92     72     95     68     91 |    709    239    276    384    692 |    706    129    273    384    688 |    709    239    276    384    692 |   2.97   2.57   1.84   1.02
mlp 784->512, batch 256               256    512    784    1 |    103     93    101    102    104 |    986    585    455    457    990 |    989    365    472    581    983 |    989    585    472    581    990 |   1.69   2.10   1.70   1.00
mlp 512->10, batch 64                  64     10    512    1 |     74     32     16     60     63 |     74     32      9     21     63 |     74     32      9     13     63 |     74     32     16     60     63 |   2.31   4.64   1.24   1.18
mlp 4096->4096, batch 32               32   4096   4096    1 |     69     56     65     38     70 |    606    397    248    325    651 |    604    401    251    426    655 |    606    401    251    426    655 |   1.51   2.42   1.42   0.92
mlp 4096->4096, batch 256             256   4096   4096    1 |    102     95     97     95    103 |   1043    935    438    413   1088 |   1010    919    558    603   1057 |   1043    935    558    603   1088 |   1.12   1.87   1.73   0.96
transformer 768->768, 128 tok         128    768    768    1 |     97     85    101     72     99 |    963    445    403    448    967 |    955    293    404    519    967 |    963    445    404    519    967 |   2.16   2.39   1.86   1.00
transformer 768->768, 2048 tok       2048    768    768    1 |    107    102    105    105    107 |   1064    710    380    968   1086 |   1100    443    291    523   1106 |   1100    710    380    968   1106 |   1.55   2.89   1.14   0.99
transformer 768->3072, 512 tok        512   3072    768    1 |    106     99    101     98    106 |   1050    813    507    586   1053 |   1019    542    460    587   1179 |   1050    813    507    587   1179 |   1.29   2.07   1.79   0.89
transformer 3072->768, 512 tok        512    768   3072    1 |    105     99    100    102    105 |   1078    848    566    857   1088 |   1062    924    560    939   1060 |   1078    924    566    939   1088 |   1.17   1.90   1.15   0.99
transformer 768->3072, 8192 tok      8192   3072    768    1 |    107    103     90    102    107 |   1189    624    677    758   1141 |   1188   1023    662   1149   1186 |   1189   1023    677   1149   1186 |   1.16   1.76   1.03   1.00
attention scores 128x128, d 64        128    128     64    1 |     88     65     95     99     81 |    225     52     28     64    189 |    225     52     28     44    189 |    225     65     95     99    189 |   3.46   2.38   2.29   1.19
logits 768->32000, batch 64            64  32000    768    1 |     86     73     83     68     86 |    743    351    160    503    844 |    822    268    160    621    904 |    822    351    160    621    904 |   2.34   5.13   1.32   0.91
conv im2col 3136 px, 576->64         3136     64    576    1 |     98     84     96     80     99 |   1049    587    399    528   1033 |   1067    451    404    825   1053 |   1067    587    404    825   1053 |   1.82   2.64   1.29   1.01
conv im2col 784 px, 1152->128         784    128   1152    1 |    100     92    100     97    101 |   1004    538    459    615    999 |    982    444    460    719    990 |   1004    538    460    719    999 |   1.87   2.18   1.40   1.00
conv im2col 196 px, 2304->256         196    256   2304    1 |    101     89    102     75    100 |    954    497    463    503    941 |    955    392    482    664    945 |    955    497    482    664    945 |   1.92   1.98   1.44   1.01
conv im2col 12544 px, 147->64       12544     64    147    1 |     96     79     96    102     96 |    928    581    369    645    916 |   1070    459    389   1020   1035 |   1070    581    389   1020   1035 |   1.84   2.75   1.05   1.03
weight grad 768x3072, batch 64        768   3072     64    1 |     98     80     91     61     97 |    928    391    377    379    967 |    986    295    365    693   1040 |    986    391    377    693   1040 |   2.52   2.62   1.42   0.95
weight grad 4096x4096, batch 256     4096   4096    256    1 |    103     97     76    100    103 |   1149    776    555    621   1157 |   1162    791    640    935   1155 |   1162    791    640    935   1157 |   1.47   1.82   1.24   1.00
weight grad 784x512, batch 16         784    512     16    1 |     78     45     63     76     76 |    446     70     96    189    477 |    543     42     97    139    483 |    543     70     97    189    483 |   7.72   5.58   2.87   1.12
input grad 784<-512, batch 64          64    784    512    1 |     96     72     96     97     96 |    764    257    263    433    733 |    766    134    263    472    732 |    766    257    263    472    733 |   2.99   2.91   1.62   1.04
input grad 4096<-4096, batch 256      256   4096   4096    1 |    103     94     99     87    103 |   1131    972    480    667   1137 |   1058    858    405    506   1062 |   1131    972    480    667   1137 |   1.16   2.36   1.70   0.99
input grad 768<-3072, 512 tok         512    768   3072    1 |    105     99    104    102    106 |   1090    879    564    587   1104 |   1064    955    474    936   1085 |   1090    955    564    936   1104 |   1.14   1.93   1.16   0.99
input grad 3072<-768, 512 tok         512   3072    768    1 |    107     99    102    101    107 |   1169    891    245    825   1197 |   1204    419    262    232   1211 |   1204    891    262    825   1211 |   1.35   4.60   1.46   0.99

best-vs-best (ours* / theirs*):
  obl                    geometric mean 2.119, lowest 1.12, we are faster on 25 of 25 shapes
  mkl                    geometric mean 2.597, lowest 1.76, we are faster on 25 of 25 shapes
  aocl                   geometric mean 1.488, lowest 1.03, we are faster on 25 of 25 shapes
  api                    geometric mean 0.975, lowest 0.44, we are faster on 12 of 25 shapes
  fastest of the above   geometric mean 1.416, lowest 1.03, we are faster on 25 of 25 shapes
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

shape                                   m      n      k pool |   our1   obl1   mkl1  aocl1   api1 |  our12  obl12  mkl12 aocl12  api12 |  our24  obl24  mkl24 aocl24  api24 |   our*   obl*   mkl*  aocl*   api* |   /obl   /mkl  /aocl   /api
mlp 784->512, batch 1                   1    512    784    1 |     38      3     26     37     35 |     54      3     26     37    110 |     51      3     26     37    102 |     54      3     26     37    110 |  17.39   2.08   1.46   0.49
mlp 784->512, batch 16                 16    512    784    1 |     66     38     71     77     67 |    406     78    113    218    389 |    404     35    115    187    395 |    406     78    115    218    395 |   5.24   3.53   1.86   1.03
mlp 784->512, batch 64                 64    512    784    1 |     92     72     95     65     92 |    710    233    273    366    698 |    707    129    273    362    697 |    710    233    273    366    698 |   3.04   2.60   1.94   1.02
mlp 784->512, batch 256               256    512    784    1 |    102     93     99    102    102 |    984    581    469    409    985 |    985    364    454    518    984 |    985    581    469    518    985 |   1.69   2.10   1.90   1.00
mlp 512->10, batch 64                  64     10    512    1 |     73     32     16     60     62 |     73     32      9     21     62 |     73     32      9     14     62 |     73     32     16     60     62 |   2.30   4.72   1.22   1.19
mlp 4096->4096, batch 32               32   4096   4096    1 |     69     55     65     38     70 |    587    392    258    334    646 |    596    401    248    501    644 |    596    401    258    501    646 |   1.49   2.31   1.19   0.92
mlp 4096->4096, batch 256             256   4096   4096    1 |    102     96     97     95    102 |   1046    954    463    474   1084 |   1021    918    484    600   1058 |   1046    954    484    600   1084 |   1.10   2.16   1.74   0.97
transformer 768->768, 128 tok         128    768    768    1 |     98     85    102     76     98 |    969    455    404    510    960 |    968    299    417    607    955 |    969    455    417    607    960 |   2.13   2.33   1.60   1.01
transformer 768->768, 2048 tok       2048    768    768    1 |    107    102    105    105    106 |   1074    907    331    596   1096 |   1098    443    327    598   1110 |   1098    907    331    598   1110 |   1.21   3.31   1.84   0.99
transformer 768->3072, 512 tok        512   3072    768    1 |    106     99    101     99    106 |   1128    899    325    635   1174 |   1137    569    457    540   1189 |   1137    899    457    635   1189 |   1.26   2.49   1.79   0.96
transformer 3072->768, 512 tok        512    768   3072    1 |    105    100    105    103    105 |   1095    868    983    900   1105 |   1060    914    700    937   1067 |   1095    914    983    937   1105 |   1.20   1.11   1.17   0.99
transformer 768->3072, 8192 tok      8192   3072    768    1 |    107    103     89    102    107 |   1196   1036    691    895   1189 |   1191   1037    694   1161   1192 |   1196   1037    694   1161   1192 |   1.15   1.72   1.03   1.00
attention scores 128x128, d 64        128    128     64    1 |     88     65     95     98     81 |    230     52     29     67    187 |    230     52     29     44    187 |    230     65     95     98    187 |   3.53   2.41   2.35   1.23
logits 768->32000, batch 64            64  32000    768    1 |     86     73     81     67     86 |    746    368    162    769    844 |    821    336    158    556    907 |    821    368    162    769    907 |   2.23   5.06   1.07   0.90
conv im2col 3136 px, 576->64         3136     64    576    1 |     99     84     96    104     99 |   1077    603    403    675   1063 |   1075    442    404   1002   1063 |   1077    603    404   1002   1063 |   1.79   2.67   1.08   1.01
conv im2col 784 px, 1152->128         784    128   1152    1 |     99     92    100     98    100 |   1009    533    456    649    998 |   1010    446    425    941   1003 |   1010    533    456    941   1003 |   1.90   2.21   1.07   1.01
conv im2col 196 px, 2304->256         196    256   2304    1 |     99     88    102     73     99 |    954    499    461    508    945 |    956    395    465    675    944 |    956    499    465    675    945 |   1.91   2.06   1.42   1.01
conv im2col 12544 px, 147->64       12544     64    147    1 |     96     79     96    102     96 |    928    579    352    648    914 |   1065    456    339   1009   1022 |   1065    579    352   1009   1022 |   1.84   3.03   1.06   1.04
weight grad 768x3072, batch 64        768   3072     64    1 |     97     79     91     62     98 |    932    439    380    437    962 |    999    283    376    716   1037 |    999    439    380    716   1037 |   2.28   2.63   1.40   0.96
weight grad 4096x4096, batch 256     4096   4096    256    1 |    105     99     76    101    105 |   1145    763    557    718   1163 |   1166    802    560    957   1161 |   1166    802    560    957   1163 |   1.45   2.08   1.22   1.00
weight grad 784x512, batch 16         784    512     16    1 |     78     46     63     73     76 |    457     71     97    193    472 |    544     42     97    142    485 |    544     71     97    193    485 |   7.71   5.58   2.82   1.12
input grad 784<-512, batch 64          64    784    512    1 |     95     72     95     96     95 |    770    250    260    438    735 |    770    134    260    476    732 |    770    250    260    476    735 |   3.08   2.96   1.62   1.05
input grad 4096<-4096, batch 256      256   4096   4096    1 |    102     95     99     87    103 |   1132    988    400    493   1137 |   1061    931    405    523   1056 |   1132    988    405    523   1137 |   1.15   2.80   2.17   1.00
input grad 768<-3072, 512 tok         512    768   3072    1 |    105    100    104    102    105 |   1089    878    279    550   1102 |   1070    954    392    931   1073 |   1089    954    392    931   1102 |   1.14   2.78   1.17   0.99
input grad 3072<-768, 512 tok         512   3072    768    1 |    107     99    103    101    107 |   1163    899    316    829   1195 |   1212    407    290    283   1220 |   1212    899    316    829   1220 |   1.35   3.83   1.46   0.99

best-vs-best (ours* / theirs*):
  obl                    geometric mean 2.092, lowest 1.10, we are faster on 25 of 25 shapes
  mkl                    geometric mean 2.660, lowest 1.11, we are faster on 25 of 25 shapes
  aocl                   geometric mean 1.486, lowest 1.03, we are faster on 25 of 25 shapes
  api                    geometric mean 0.985, lowest 0.49, we are faster on 13 of 25 shapes
  fastest of the above   geometric mean 1.364, lowest 1.03, we are faster on 25 of 25 shapes
```
