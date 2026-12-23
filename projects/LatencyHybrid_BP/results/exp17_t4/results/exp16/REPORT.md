# Experiment 16: fixed overhead, register-resident persistent kernel, CUDA-graph launch (T4, B = 1)



All rows: layered SPA. RegBP = lh/regkernel.py (bit indices and check messages in registers, LLR copy inside the kernel); 'inline' = syndrome taken inside the layered pass (stop after an iteration with all checks satisfied and no hard-decision flip); 'graph' = B = 1 decode replayed through a CUDA graph. LH = exp12 layered LH v1 model (no retraining).



## 5G_BG1_k528_n704

Eval Eb/N0 3.5 and 3.75 dB; B=1 latency and throughput at 3.75 dB. Learned models: 

![pareto](pareto_5G_BG1_k528_n704.png)

| decoder | FER @3.5 | FER @3.75 | frame errors @3.75 | mean iters @3.75 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RegBP(100) w8 pass + graph | 2.71e-04 | 5.82e-05 | 61 | 3.36 | 0.083 | 0.078 | 0.105 | 0.133 | 382,546 | 954,492 | 868,764 |
| RegBP(25) w8 pass + graph | 7.86e-04 | 1.58e-04 | 166 | 3.35 | 0.087 | 0.080 | 0.121 | 0.147 | 324,734 | 906,495 | 876,701 |
| LH v1 front 7 + graphed RegBP, cap 100 (7+3+30x3) | 1.64e-04 | 4.01e-05 | 42 | 3.36 | 0.131 | 0.115 | 0.149 | 0.184 | 306,478 | 496,315 | 347,527 |
| LH v1 front 12 + graphed RegBP, cap 99 (12+3+28x3) | 1.72e-04 | 4.39e-05 | 46 | 3.36 | 0.124 | 0.118 | 0.163 | 0.206 | 301,728 | 904,897 | 426,911 |
| LH v1 front 17 + graphed RegBP, cap 101 (17+3+27x3) | 1.91e-04 | 3.81e-05 | 40 | 3.36 | 0.119 | 0.115 | 0.151 | 0.180 | 311,385 | 915,640 | 435,878 |
| LH v1 front 27 + graphed RegBP, cap 99 (27+3+23x3) | 1.95e-04 | 4.39e-05 | 46 | 3.36 | 0.118 | 0.115 | 0.146 | 0.183 | 319,842 | 916,917 | 554,595 |

Fixed overhead (median): 

Per-iteration cost at B=1:  (RegBP rows use 8 warps)

Validation: 

## 5G_BG1_k1056_n1408

Eval Eb/N0 2.75 and 3.0 dB; B=1 latency and throughput at 3.0 dB. Learned models: 

![pareto](pareto_5G_BG1_k1056_n1408.png)

| decoder | FER @2.75 | FER @3.0 | frame errors @3.0 | mean iters @3.0 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RegBP(100) w32 pass + graph | 5.01e-03 | 3.07e-04 | 322 | 5.27 | 0.225 | 0.212 | 0.314 | 0.389 | 93,807 | 127,673 | 127,576 |
| RegBP(25) w32 pass + graph | 9.26e-03 | 8.41e-04 | 882 | 5.24 | 0.224 | 0.212 | 0.312 | 0.388 | 94,794 | 123,659 | 130,283 |
| LH v1 front 7 + graphed RegBP, cap 100 (7+3+30x3) | 3.66e-03 | 1.81e-04 | 190 | 5.25 | 0.363 | 0.252 | 0.412 | 1.510 | 15,982 | 62,776 | 43,184 |
| LH v1 front 12 + graphed RegBP, cap 99 (12+3+28x3) | 3.67e-03 | 1.79e-04 | 188 | 5.25 | 0.281 | 0.252 | 0.351 | 0.441 | 86,271 | 117,125 | 77,065 |
| LH v1 front 17 + graphed RegBP, cap 101 (17+3+27x3) | 3.69e-03 | 1.87e-04 | 196 | 5.26 | 0.265 | 0.251 | 0.351 | 0.439 | 85,641 | 132,268 | 88,556 |
| LH v1 front 27 + graphed RegBP, cap 99 (27+3+23x3) | 3.80e-03 | 1.94e-04 | 203 | 5.26 | 0.267 | 0.251 | 0.349 | 0.431 | 87,301 | 130,873 | 96,079 |

Fixed overhead (median): 

Per-iteration cost at B=1:  (RegBP rows use 32 warps)

Validation: 

## 5G_BG2_k128_n256

Eval Eb/N0 3.0 and 3.5 dB; B=1 latency and throughput at 3.5 dB. Learned models: 

![pareto](pareto_5G_BG2_k128_n256.png)

| decoder | FER @3.0 | FER @3.5 | frame errors @3.5 | mean iters @3.5 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RegBP(100) w16 pass + graph | 4.35e-04 | 2.77e-05 | 29 | 2.86 | 0.049 | 0.049 | 0.061 | 0.068 | 610,911 | 1,483,534 | 1,593,800 |
| RegBP(25) w16 pass + graph | 1.10e-03 | 9.73e-05 | 102 | 2.86 | 0.050 | 0.049 | 0.063 | 0.075 | 620,886 | 1,486,909 | 1,616,641 |
| LH v1 front 7 + graphed RegBP, cap 100 (7+3+30x3) | 2.40e-04 | 1.53e-05 | 16 | 2.86 | 0.087 | 0.084 | 0.105 | 0.129 | 420,513 | 298,658 | 543,080 |
| LH v1 front 12 + graphed RegBP, cap 99 (12+3+28x3) | 2.29e-04 | 1.43e-05 | 15 | 2.86 | 0.086 | 0.083 | 0.105 | 0.123 | 427,261 | 1,395,158 | 524,462 |
| LH v1 front 17 + graphed RegBP, cap 101 (17+3+27x3) | 2.48e-04 | 1.62e-05 | 17 | 2.86 | 0.083 | 0.081 | 0.099 | 0.111 | 451,421 | 1,405,641 | 391,287 |
| LH v1 front 27 + graphed RegBP, cap 99 (27+3+23x3) | 2.67e-04 | 1.72e-05 | 18 | 2.86 | 0.084 | 0.081 | 0.102 | 0.115 | 440,214 | 1,394,968 | 503,798 |

Fixed overhead (median): 

Per-iteration cost at B=1:  (RegBP rows use 16 warps)

Validation: 
