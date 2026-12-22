# Experiment 4: learned K-parallel diversity, deep Monte Carlo (base spa; configs T0:R:Tr:K = 20:4:5:4,10:6:5:4)



All rows early-stopping, one T4 session, same frames for every row. K rows per unsolved frame after T0; copy 0 = plain BP; first converged copy wins.



## 5G_BG1_k528_n704

Eval Eb/N0 3.5 and 3.75 dB; B=1 latency and throughput at 3.75 dB. Learned models: 20+4x5,K4: 8513 params, trained 15.0 min (2043 steps); 10+6x5,K4: 8513 params, trained 15.0 min (1652 steps)

![pareto](pareto_5G_BG1_k528_n704.png)

| decoder | FER @3.5 | FER @3.75 | frame errors @3.75 | mean iters @3.75 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP spa (40) | 1.02e-03 | 1.98e-04 | 208 | 6.27 | 1.297 | 1.427 | 1.563 | 1.997 | 16,377 | 16,943 | 17,282 |
| BP spa (50) | 8.30e-04 | 1.52e-04 | 159 | 6.28 | 1.286 | 1.421 | 1.501 | 2.013 | 16,101 | 16,987 | 17,291 |
| PT-learned 20+4x5 (K4) at K=2 | 7.71e-04 | 1.32e-04 | 138 | 6.27 | 1.511 | 1.649 | 1.750 | 2.228 | 14,728 | 16,817 | 16,914 |
| PT-learned 20+4x5 (K4) at K=4 | 7.81e-04 | 1.31e-04 | 137 | 6.27 | 1.552 | 1.689 | 1.796 | 2.266 | 14,899 | 16,831 | 16,953 |
| PT-learned 10+6x5 (K4) at K=2 | 1.52e-03 | 3.35e-04 | 351 | 6.27 | 1.607 | 1.721 | 1.837 | 4.263 | 10,899 | 15,372 | 12,839 |
| PT-learned 10+6x5 (K4) at K=4 | 1.52e-03 | 3.35e-04 | 351 | 6.27 | 1.601 | 1.717 | 1.817 | 4.170 | 10,857 | 15,409 | 12,850 |

## 5G_BG1_k1056_n1408

Eval Eb/N0 3.0 and 3.25 dB; B=1 latency and throughput at 3.25 dB. Learned models: 20+4x5,K4: 8513 params, trained 15.1 min (1801 steps); 10+6x5,K4: 8513 params, trained 15.0 min (1630 steps)

![pareto](pareto_5G_BG1_k1056_n1408.png)

| decoder | FER @3.0 | FER @3.25 | frame errors @3.25 | mean iters @3.25 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP spa (40) | 1.10e-03 | 7.82e-05 | 82 | 8.33 | 1.557 | 1.485 | 2.093 | 2.202 | 8,409 | 7,925 | 8,069 |
| BP spa (50) | 7.67e-04 | 5.63e-05 | 59 | 8.34 | 1.548 | 1.479 | 2.082 | 2.175 | 8,468 | 7,933 | 8,067 |
| PT-learned 20+4x5 (K4) at K=2 | 1.08e-03 | 7.34e-05 | 77 | 8.33 | 1.754 | 1.677 | 2.286 | 2.386 | 7,911 | 7,562 | 7,937 |
| PT-learned 20+4x5 (K4) at K=4 | 1.08e-03 | 7.34e-05 | 77 | 8.33 | 1.756 | 1.676 | 2.288 | 2.474 | 7,932 | 7,568 | 7,932 |
| PT-learned 10+6x5 (K4) at K=2 | - | - | - | - | - | - | - | - | nan | nan | nan |
| PT-learned 10+6x5 (K4) at K=4 | - | - | - | - | - | - | - | - | nan | nan | nan |

## 5G_BG2_k128_n256

Eval Eb/N0 3.0 and 3.5 dB; B=1 latency and throughput at 3.5 dB. Learned models: 20+4x5,K4: 8401 params, trained 15.0 min (6933 steps); 10+6x5,K4: 8401 params, trained 15.0 min (5423 steps)

![pareto](pareto_5G_BG2_k128_n256.png)

| decoder | FER @3.0 | FER @3.5 | frame errors @3.5 | mean iters @3.5 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP spa (40) | 1.59e-03 | 1.37e-04 | 144 | 4.90 | 0.985 | 0.832 | 1.413 | 1.451 | 31,916 | 93,591 | 78,168 |
| BP spa (50) | 1.30e-03 | 1.07e-04 | 112 | 4.90 | 0.979 | 0.824 | 1.392 | 1.443 | 32,180 | 93,169 | 75,950 |
| PT-learned 20+4x5 (K4) at K=2 | 1.28e-03 | 8.30e-05 | 87 | 4.90 | 1.206 | 1.034 | 1.627 | 2.070 | 25,131 | 88,537 | 71,450 |
| PT-learned 20+4x5 (K4) at K=4 | 1.28e-03 | 8.30e-05 | 87 | 4.90 | 1.193 | 1.038 | 1.625 | 1.677 | 25,174 | 87,606 | 71,440 |
| PT-learned 10+6x5 (K4) at K=2 | 2.57e-03 | 2.39e-04 | 251 | 4.90 | 1.222 | 1.032 | 1.696 | 1.779 | 23,655 | 77,232 | 57,964 |
| PT-learned 10+6x5 (K4) at K=4 | 2.57e-03 | 2.40e-04 | 252 | 4.90 | 1.261 | 1.052 | 1.729 | 2.149 | 22,972 | 77,776 | 58,031 |
