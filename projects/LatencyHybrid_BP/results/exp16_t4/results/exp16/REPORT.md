# Experiment 16: fixed overhead, register-resident persistent kernel, CUDA-graph launch (T4, B = 1)



All rows: layered SPA. RegBP = lh/regkernel.py (bit indices and check messages in registers, LLR copy inside the kernel); 'inline' = syndrome taken inside the layered pass (stop after an iteration with all checks satisfied and no hard-decision flip); 'graph' = B = 1 decode replayed through a CUDA graph. LH = exp12 layered LH v1 model (no retraining).



## 5G_BG1_k528_n704

Eval Eb/N0 3.5 and 3.75 dB; B=1 latency and throughput at 3.75 dB. Learned models: 

![pareto](pareto_5G_BG1_k528_n704.png)

| decoder | FER @3.5 | FER @3.75 | frame errors @3.75 | mean iters @3.75 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Persistent layered BP(100) w16 reused [exp14] | 2.94e-04 | 5.63e-05 | 59 | 3.36 | 0.169 | 0.163 | 0.215 | 0.267 | 221,208 | 411,884 | 358,789 |
| Persistent layered BP(100) w16 reused + graph | 2.94e-04 | 5.63e-05 | 59 | 3.36 | 0.128 | 0.117 | 0.173 | 0.228 | 215,955 | 410,879 | 353,861 |
| RegBP(100) w8 pass | 2.71e-04 | 5.82e-05 | 61 | 3.36 | 0.111 | 0.108 | 0.143 | 0.200 | 385,345 | 957,867 | 865,103 |
| RegBP(100) w8 inline | 2.75e-04 | 5.82e-05 | 61 | 4.36 | 0.129 | 0.123 | 0.161 | 0.221 | 276,173 | 465,365 | 443,244 |
| RegBP(100) w8 pass + graph | 2.71e-04 | 5.82e-05 | 61 | 3.36 | 0.083 | 0.077 | 0.108 | 0.138 | 402,793 | 956,537 | 856,290 |
| RegBP(100) w8 inline + graph | 2.75e-04 | 5.82e-05 | 61 | 4.36 | 0.112 | 0.106 | 0.156 | 0.179 | 265,607 | 461,587 | 438,889 |
| Persistent layered BP(25) w16 reused [exp14] | 7.82e-04 | 1.57e-04 | 165 | 3.35 | 0.167 | 0.158 | 0.216 | 0.267 | 226,707 | 412,713 | 335,010 |
| Persistent layered BP(25) w16 reused + graph | 7.82e-04 | 1.57e-04 | 165 | 3.35 | 0.130 | 0.119 | 0.176 | 0.232 | 214,849 | 398,554 | 335,145 |
| RegBP(25) w8 pass | 7.86e-04 | 1.58e-04 | 166 | 3.35 | 0.111 | 0.109 | 0.139 | 0.179 | 394,280 | 954,626 | 753,262 |
| RegBP(25) w8 inline | 7.93e-04 | 1.58e-04 | 166 | 4.36 | 0.124 | 0.118 | 0.151 | 0.203 | 273,907 | 464,883 | 427,394 |
| RegBP(25) w8 pass + graph | 7.86e-04 | 1.58e-04 | 166 | 3.35 | 0.084 | 0.079 | 0.113 | 0.142 | 364,789 | 947,358 | 781,443 |
| RegBP(25) w8 inline + graph | 7.93e-04 | 1.58e-04 | 166 | 4.36 | 0.104 | 0.098 | 0.130 | 0.159 | 274,287 | 453,675 | 419,887 |
| LH v1 cap 100 exp14 lean path | 1.45e-04 | 3.72e-05 | 39 | 3.36 | 0.235 | 0.218 | 0.280 | 0.350 | 179,989 | 294,250 | 208,569 |
| LH v1 cap 100 + graphed RegBP front (pass) | 1.53e-04 | 4.01e-05 | 42 | 3.36 | 0.128 | 0.113 | 0.148 | 0.188 | 313,575 | 497,750 | 328,518 |
| LH v1 cap 100 + graphed RegBP front (inline) | 1.79e-04 | 4.29e-05 | 45 | 4.36 | 0.155 | 0.136 | 0.171 | 0.266 | 54,387 | 314,963 | 243,785 |

Fixed overhead (median): sync only: 0.0069 ms; copy 1 frame: 0.0172 ms; PersistentBP(0) w16 reuse eager: 0.0839 ms; PersistentBP(0) w16 reuse graph: 0.0309 ms; RegBP(0) w16 eager: 0.0906 ms; RegBP(0) w16 graph: 0.0402 ms

Per-iteration cost at B=1: PersistentBP w16: 78.5 us; RegBP w8: 20.9 us; RegBP inline w8: 44.6 us; RegBP w16: 49.1 us; RegBP inline w16: 51.0 us; RegBP w32: 44.2 us; RegBP inline w32: 51.1 us (RegBP rows use 8 warps)

Validation: RegBP pass vs PersistentBP: {'frames': 16384, 'frames_with_other_bits': 9, 'frame_errors': [5, 9], 'frames_with_other_iters': 11}; RegBP inline vs PersistentBP: {'frames': 16384, 'frames_with_other_bits': 9, 'frame_errors': [5, 9], 'frames_with_other_iters': 16378}; RegBP graph replay vs eager (B=1): {'frames': 500, 'other_decisions': 0}; LH graphed RegBP front vs exp14 LH (B=1): {'frames': 2000, 'other_decisions': 0}; LH RegBP front vs exp14 LH (batched): {'frames': 16384, 'frames_with_other_bits': 5, 'frame_errors': [3, 5], 'frames_with_other_iters': 7}

## 5G_BG1_k1056_n1408

Eval Eb/N0 2.75 and 3.0 dB; B=1 latency and throughput at 3.0 dB. Learned models: 

![pareto](pareto_5G_BG1_k1056_n1408.png)

| decoder | FER @2.75 | FER @3.0 | frame errors @3.0 | mean iters @3.0 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Persistent layered BP(100) w16 reused [exp14] | 5.01e-03 | 3.07e-04 | 322 | 5.27 | 0.351 | 0.331 | 0.482 | 0.624 | 88,504 | 116,454 | 111,560 |
| Persistent layered BP(100) w16 reused + graph | 5.01e-03 | 3.07e-04 | 322 | 5.27 | 0.312 | 0.290 | 0.443 | 0.590 | 88,951 | 108,314 | 109,310 |
| RegBP(100) w32 pass | 5.01e-03 | 3.07e-04 | 322 | 5.27 | 0.246 | 0.233 | 0.335 | 0.409 | 93,067 | 128,883 | 127,321 |
| RegBP(100) w32 inline | 5.01e-03 | 3.07e-04 | 322 | 6.27 | 0.377 | 0.359 | 0.503 | 0.617 | 56,764 | 72,604 | 72,348 |
| RegBP(100) w32 pass + graph | 5.01e-03 | 3.07e-04 | 322 | 5.27 | 0.226 | 0.213 | 0.315 | 0.395 | 93,494 | 129,864 | 128,339 |
| RegBP(100) w32 inline + graph | 5.01e-03 | 3.07e-04 | 322 | 6.27 | 0.354 | 0.335 | 0.482 | 0.585 | 56,895 | 69,547 | 69,719 |
| Persistent layered BP(25) w16 reused [exp14] | 9.26e-03 | 8.41e-04 | 882 | 5.24 | 0.349 | 0.329 | 0.482 | 0.617 | 87,982 | 116,206 | 123,523 |
| Persistent layered BP(25) w16 reused + graph | 9.26e-03 | 8.41e-04 | 882 | 5.24 | 0.309 | 0.290 | 0.444 | 0.563 | 88,353 | 120,329 | 125,583 |
| RegBP(25) w32 pass | 9.26e-03 | 8.41e-04 | 882 | 5.24 | 0.245 | 0.233 | 0.334 | 0.410 | 93,705 | 128,215 | 131,695 |
| RegBP(25) w32 inline | 9.26e-03 | 8.41e-04 | 882 | 6.24 | 0.377 | 0.359 | 0.503 | 0.618 | 56,770 | 70,238 | 71,561 |
| RegBP(25) w32 pass + graph | 9.26e-03 | 8.41e-04 | 882 | 5.24 | 0.223 | 0.212 | 0.313 | 0.391 | 92,911 | 126,892 | 131,621 |
| RegBP(25) w32 inline + graph | 9.26e-03 | 8.41e-04 | 882 | 6.24 | 0.352 | 0.335 | 0.481 | 0.582 | 56,803 | 69,536 | 71,598 |
| LH v1 cap 100 exp14 lean path | 3.65e-03 | 1.83e-04 | 192 | 5.25 | 0.506 | 0.391 | 0.624 | 2.120 | 16,473 | 60,601 | 42,762 |
| LH v1 cap 100 + graphed RegBP front (pass) | 3.67e-03 | 1.80e-04 | 189 | 5.25 | 0.355 | 0.250 | 0.408 | 1.412 | 16,601 | 60,819 | 41,541 |
| LH v1 cap 100 + graphed RegBP front (inline) | 3.66e-03 | 1.86e-04 | 195 | 6.21 | 0.550 | 0.377 | 1.456 | 1.619 | 15,630 | 44,134 | 33,472 |

Fixed overhead (median): sync only: 0.0084 ms; copy 1 frame: 0.0211 ms; PersistentBP(0) w16 reuse eager: 0.0939 ms; PersistentBP(0) w16 reuse graph: 0.0317 ms; RegBP(0) w16 eager: 0.0948 ms; RegBP(0) w16 graph: 0.0489 ms

Per-iteration cost at B=1: PersistentBP w16: 139.4 us; RegBP w8: 63.0 us; RegBP inline w8: 72.0 us; RegBP w16: 60.6 us; RegBP inline w16: 77.1 us; RegBP w32: 53.3 us; RegBP inline w32: 136.4 us (RegBP rows use 32 warps)

Validation: RegBP pass vs PersistentBP: {'frames': 16384, 'frames_with_other_bits': 0, 'frame_errors': [80, 80], 'frames_with_other_iters': 0}; RegBP inline vs PersistentBP: {'frames': 16384, 'frames_with_other_bits': 0, 'frame_errors': [80, 80], 'frames_with_other_iters': 16304}; RegBP graph replay vs eager (B=1): {'frames': 500, 'other_decisions': 0}; LH graphed RegBP front vs exp14 LH (B=1): {'frames': 2000, 'other_decisions': 2}; LH RegBP front vs exp14 LH (batched): {'frames': 16384, 'frames_with_other_bits': 18, 'frame_errors': [53, 53], 'frames_with_other_iters': 8}

## 5G_BG2_k128_n256

Eval Eb/N0 3.0 and 3.5 dB; B=1 latency and throughput at 3.5 dB. Learned models: 

![pareto](pareto_5G_BG2_k128_n256.png)

| decoder | FER @3.0 | FER @3.5 | frame errors @3.5 | mean iters @3.5 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Persistent layered BP(100) w16 reused [exp14] | 4.35e-04 | 2.77e-05 | 29 | 2.86 | 0.104 | 0.099 | 0.127 | 0.208 | 515,356 | 1,408,968 | 1,686,950 |
| Persistent layered BP(100) w16 reused + graph | 4.35e-04 | 2.77e-05 | 29 | 2.86 | 0.062 | 0.060 | 0.082 | 0.097 | 514,335 | 1,401,710 | 1,649,731 |
| RegBP(100) w16 pass | 4.35e-04 | 2.77e-05 | 29 | 2.86 | 0.096 | 0.091 | 0.117 | 0.140 | 624,168 | 1,496,176 | 1,622,119 |
| RegBP(100) w16 inline | 4.31e-04 | 2.86e-05 | 30 | 3.86 | 0.094 | 0.089 | 0.116 | 0.140 | 496,132 | 1,007,771 | 949,668 |
| RegBP(100) w16 pass + graph | 4.35e-04 | 2.77e-05 | 29 | 2.86 | 0.049 | 0.048 | 0.062 | 0.073 | 609,652 | 1,490,891 | 1,615,728 |
| RegBP(100) w16 inline + graph | 4.31e-04 | 2.86e-05 | 30 | 3.86 | 0.064 | 0.063 | 0.079 | 0.091 | 463,216 | 981,463 | 938,424 |
| Persistent layered BP(25) w16 reused [exp14] | 1.10e-03 | 9.73e-05 | 102 | 2.86 | 0.104 | 0.098 | 0.130 | 0.215 | 514,108 | 1,333,499 | 1,488,675 |
| Persistent layered BP(25) w16 reused + graph | 1.10e-03 | 9.73e-05 | 102 | 2.86 | 0.063 | 0.061 | 0.082 | 0.098 | 464,748 | 1,382,430 | 1,643,950 |
| RegBP(25) w16 pass | 1.10e-03 | 9.73e-05 | 102 | 2.86 | 0.094 | 0.087 | 0.116 | 0.142 | 625,226 | 1,501,794 | 1,649,463 |
| RegBP(25) w16 inline | 1.10e-03 | 9.73e-05 | 102 | 3.86 | 0.092 | 0.088 | 0.113 | 0.132 | 488,365 | 1,007,946 | 945,456 |
| RegBP(25) w16 pass + graph | 1.10e-03 | 9.73e-05 | 102 | 2.86 | 0.050 | 0.049 | 0.064 | 0.074 | 632,289 | 1,493,545 | 1,482,035 |
| RegBP(25) w16 inline + graph | 1.10e-03 | 9.73e-05 | 102 | 3.86 | 0.064 | 0.062 | 0.080 | 0.093 | 480,589 | 992,998 | 937,431 |
| LH v1 cap 100 exp14 lean path | 2.59e-04 | 1.53e-05 | 16 | 2.86 | 0.155 | 0.150 | 0.182 | 0.241 | 364,869 | 237,493 | 519,156 |
| LH v1 cap 100 + graphed RegBP front (pass) | 2.59e-04 | 1.43e-05 | 15 | 2.86 | 0.084 | 0.081 | 0.101 | 0.118 | 404,805 | 309,377 | 544,935 |
| LH v1 cap 100 + graphed RegBP front (inline) | 2.40e-04 | 1.34e-05 | 14 | 3.86 | 0.105 | 0.098 | 0.125 | 0.180 | 363,918 | 284,805 | 454,748 |

Fixed overhead (median): sync only: 0.0081 ms; copy 1 frame: 0.0199 ms; PersistentBP(0) w16 reuse eager: 0.0918 ms; PersistentBP(0) w16 reuse graph: 0.0300 ms; RegBP(0) w16 eager: 0.0893 ms; RegBP(0) w16 graph: 0.0315 ms

Per-iteration cost at B=1: PersistentBP w16: 30.7 us; RegBP w8: 22.2 us; RegBP inline w8: 26.7 us; RegBP w16: 21.2 us; RegBP inline w16: 25.3 us; RegBP w32: 35.2 us; RegBP inline w32: 42.5 us (RegBP rows use 16 warps)

Validation: RegBP pass vs PersistentBP: {'frames': 16384, 'frames_with_other_bits': 0, 'frame_errors': [11, 11], 'frames_with_other_iters': 0}; RegBP inline vs PersistentBP: {'frames': 16384, 'frames_with_other_bits': 0, 'frame_errors': [11, 11], 'frames_with_other_iters': 16374}; RegBP graph replay vs eager (B=1): {'frames': 500, 'other_decisions': 0}; LH graphed RegBP front vs exp14 LH (B=1): {'frames': 2000, 'other_decisions': 0}; LH RegBP front vs exp14 LH (batched): {'frames': 16384, 'frames_with_other_bits': 3, 'frame_errors': [10, 9], 'frames_with_other_iters': 2}
