# Experiment 4: learned K-parallel diversity, deep Monte Carlo (base spa; configs T0:R:Tr:K = 20:4:5:2)



All rows early-stopping, one T4 session, same frames for every row. K rows per unsolved frame after T0; copy 0 = plain BP; first converged copy wins.



## 5G_BG1_k528_n704

Eval Eb/N0 3.5 and 3.75 dB; B=1 latency and throughput at 3.75 dB. Learned models: 20+4x5,K2: 8465 params, trained 15.1 min (2101 steps)

![pareto](pareto_5G_BG1_k528_n704.png)

| decoder | FER @3.5 | FER @3.75 | frame errors @3.75 | mean iters @3.75 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP spa (40) | 1.02e-03 | 1.97e-04 | 207 | 6.27 | 1.267 | 1.409 | 1.491 | 1.984 | 16,454 | 17,107 | 17,447 |
| BP spa (50) | 8.30e-04 | 1.52e-04 | 159 | 6.28 | 1.283 | 1.423 | 1.512 | 2.001 | 16,298 | 17,113 | 17,445 |
| PT-learned 20+4x5 (K2) at K=2 | 8.89e-04 | 1.65e-04 | 173 | 6.27 | 1.287 | 1.420 | 1.502 | 1.987 | 15,867 | 17,064 | 17,148 |
| PT-learned 20+6x5 (K2, trained R=4) at K=2 | 7.86e-04 | 1.27e-04 | 133 | 6.27 | 1.303 | 1.431 | 1.586 | 2.003 | 15,625 | 17,070 | 17,157 |

## 5G_BG1_k1056_n1408

Eval Eb/N0 3.0 and 3.25 dB; B=1 latency and throughput at 3.25 dB. Learned models: 20+4x5,K2: 8465 params, trained 15.0 min (1825 steps)

![pareto](pareto_5G_BG1_k1056_n1408.png)

| decoder | FER @3.0 | FER @3.25 | frame errors @3.25 | mean iters @3.25 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP spa (40) | 1.10e-03 | 7.82e-05 | 82 | 8.33 | 1.561 | 1.478 | 2.083 | 2.303 | 8,593 | 8,012 | 8,092 |
| BP spa (50) | 7.67e-04 | 5.63e-05 | 59 | 8.34 | 1.573 | 1.489 | 2.095 | 2.328 | 8,532 | 8,016 | 8,095 |
| PT-learned 20+4x5 (K2) at K=2 | 1.16e-03 | 8.77e-05 | 92 | 8.33 | 1.568 | 1.490 | 2.097 | 2.233 | 8,215 | 7,661 | 7,942 |
| PT-learned 20+6x5 (K2, trained R=4) at K=2 | 9.42e-04 | 6.58e-05 | 69 | 8.33 | 1.568 | 1.482 | 2.091 | 2.357 | 8,212 | 7,653 | 7,931 |

## 5G_BG2_k128_n256

Eval Eb/N0 3.0 and 3.5 dB; B=1 latency and throughput at 3.5 dB. Learned models: 20+4x5,K2: 8353 params, trained 15.0 min (7074 steps)

![pareto](pareto_5G_BG2_k128_n256.png)

| decoder | FER @3.0 | FER @3.5 | frame errors @3.5 | mean iters @3.5 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP spa (40) | 1.59e-03 | 1.37e-04 | 144 | 4.90 | 0.977 | 0.822 | 1.395 | 1.460 | 32,009 | 93,818 | 78,874 |
| BP spa (50) | 1.30e-03 | 1.06e-04 | 111 | 4.90 | 0.978 | 0.827 | 1.398 | 1.436 | 32,071 | 93,822 | 76,652 |
| PT-learned 20+4x5 (K2) at K=2 | 1.74e-03 | 1.13e-04 | 119 | 4.90 | 0.997 | 0.830 | 1.425 | 1.724 | 28,215 | 91,230 | 72,570 |
| PT-learned 20+6x5 (K2, trained R=4) at K=2 | 1.67e-03 | 9.44e-05 | 99 | 4.90 | 0.991 | 0.841 | 1.415 | 1.488 | 27,491 | 90,297 | 68,764 |
