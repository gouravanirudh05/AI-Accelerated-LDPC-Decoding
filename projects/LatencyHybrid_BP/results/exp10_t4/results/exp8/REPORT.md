# Experiment 8: ours vs trained BP-SGT, all on the fused Triton BP, one T4 session, same frames



SGT rows use the final BP-SGT checkpoints (k = 0.5 n, restart every 10 or 40 iterations). Ours: fused SPA for 15 iterations, unsolved frames continue: 5 plain iterations + rounds of 5 with messages kept, K = 4 copies (copy 0 plain BP). All BP is the fused Triton kernel. Equal total BP iterations: cap 50 vs SGT 5x10 / BP(50), cap 200 vs SGT 5x40 / BP(200).



## 5G_BG1_k528_n704

Eval Eb/N0 3.5 and 3.75 dB; B=1 latency and throughput at 3.75 dB. Learned models: LH v1: 8513 params, trained 20.1 min (2701 steps); LH v2: 32819 params, trained 25.0 min (1656 steps)

![pareto](pareto_5G_BG1_k528_n704.png)

| decoder | FER @3.5 | FER @3.75 | frame errors @3.75 | mean iters @3.75 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 8.58e-04 | 1.59e-04 | 167 | 6.28 | 0.334 | 0.322 | 0.385 | 0.453 | 43,951 | 53,701 | 53,903 |
| Fused BP(200) | 4.69e-04 | 7.72e-05 | 81 | 6.29 | 0.345 | 0.337 | 0.390 | 0.474 | 44,264 | 51,661 | 52,020 |
| SGT 5x10 + fused BP | 1.65e-03 | 3.33e-04 | 349 | 6.33 | 0.541 | 0.488 | 0.560 | 3.906 | 13,613 | 35,820 | 34,919 |
| SGT 5x40 + fused BP | 4.81e-04 | 1.04e-04 | 109 | 6.29 | 0.502 | 0.491 | 0.582 | 0.788 | 39,565 | 47,551 | 48,170 |
| LH v1 K=4 + fused BP (20+6x5) | 3.85e-04 | 6.77e-05 | 71 | 6.27 | 0.477 | 0.341 | 0.400 | 0.469 | 43,895 | 49,991 | 45,694 |
| LH v1 K=4 + fused BP (20+36x5) | 2.06e-04 | 3.91e-05 | 41 | 6.28 | 0.358 | 0.345 | 0.397 | 0.521 | 43,863 | 49,196 | 45,747 |
| LH v2 K=4 + fused BP (20+6x5) | 4.23e-04 | 6.68e-05 | 70 | 6.27 | 0.353 | 0.339 | 0.390 | 0.460 | 44,244 | 49,407 | 41,626 |
| LH v2 K=4 + fused BP (20+36x5) | 2.17e-04 | 4.01e-05 | 42 | 6.28 | 0.367 | 0.349 | 0.418 | 0.592 | 44,168 | 48,597 | 41,536 |

Published (COMPARISON.md) FER at 3.5 / 3.75 dB: BP(50): 8.46e-04 / 1.68e-04; SGT 5x10: 1.80e-03 / 3.14e-04; SGT 5x40: 6.55e-04 / 8.10e-05

## 5G_BG1_k1056_n1408

Eval Eb/N0 2.75 and 3.0 dB; B=1 latency and throughput at 3.0 dB. Learned models: LH v1: 8513 params, trained 20.0 min (2399 steps); LH v2: 32819 params, trained 25.0 min (1543 steps)

![pareto](pareto_5G_BG1_k1056_n1408.png)

| decoder | FER @2.75 | FER @3.0 | frame errors @3.0 | mean iters @3.0 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 9.92e-03 | 8.93e-04 | 936 | 9.80 | 0.408 | 0.376 | 0.507 | 0.627 | 17,821 | 16,014 | 16,406 |
| Fused BP(200) | 6.32e-03 | 4.13e-04 | 433 | 9.88 | 0.412 | 0.381 | 0.516 | 0.654 | 17,991 | 15,326 | 16,055 |
| SGT 5x10 + fused BP | 2.18e-02 | 2.54e-03 | 2662 | 11.46 | 1.854 | 0.518 | 4.921 | 9.905 | 1,044 | 1,032 | 1,104 |
| SGT 5x40 + fused BP | 6.24e-03 | 4.54e-04 | 476 | 9.88 | 0.530 | 0.502 | 0.640 | 0.736 | 17,888 | 11,053 | 13,007 |
| LH v1 K=4 + fused BP (20+6x5) | 6.29e-03 | 4.55e-04 | 477 | 9.79 | 0.525 | 0.364 | 0.518 | 1.717 | 6,791 | 6,336 | 9,281 |
| LH v1 K=4 + fused BP (20+36x5) | 4.34e-03 | 2.39e-04 | 251 | 9.83 | 0.552 | 0.382 | 0.646 | 1.811 | 6,830 | 4,075 | 4,469 |
| LH v2 K=4 + fused BP (20+6x5) | 6.34e-03 | 4.56e-04 | 478 | 9.79 | 0.586 | 0.367 | 0.500 | 1.736 | 3,550 | 2,312 | 4,048 |
| LH v2 K=4 + fused BP (20+36x5) | 4.33e-03 | 2.38e-04 | 250 | 9.84 | 0.607 | 0.384 | 0.541 | 1.754 | 3,528 | 2,191 | 2,758 |

Published (COMPARISON.md) FER at 2.75 / 3.0 dB: BP(50): 1.02e-02 / 1.04e-03; SGT 5x10: 2.24e-02 / 2.26e-03; SGT 5x40: 6.10e-03 / 4.24e-04

## 5G_BG2_k128_n256

Eval Eb/N0 3.0 and 3.5 dB; B=1 latency and throughput at 3.5 dB. Learned models: LH v1: 8401 params, trained 20.0 min (9072 steps); LH v2: 32707 params, trained 25.0 min (5501 steps)

![pareto](pareto_5G_BG2_k128_n256.png)

| decoder | FER @3.0 | FER @3.5 | frame errors @3.5 | mean iters @3.5 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 1.27e-03 | 1.07e-04 | 112 | 4.90 | 0.331 | 0.323 | 0.369 | 0.458 | 78,621 | 90,172 | 89,380 |
| Fused BP(200) | 6.48e-04 | 4.48e-05 | 47 | 4.91 | 0.345 | 0.337 | 0.391 | 0.458 | 79,837 | 89,925 | 85,759 |
| SGT 5x10 + fused BP | 1.54e-03 | 1.54e-04 | 162 | 4.91 | 0.496 | 0.480 | 0.549 | 0.600 | 66,808 | 73,026 | 72,233 |
| SGT 5x40 + fused BP | 4.92e-04 | 3.62e-05 | 38 | 4.91 | 0.486 | 0.480 | 0.550 | 0.683 | 68,078 | 89,145 | 79,420 |
| LH v1 K=4 + fused BP (20+6x5) | 5.15e-04 | 4.39e-05 | 46 | 4.90 | 0.429 | 0.334 | 0.613 | 0.704 | 78,956 | 90,320 | 75,981 |
| LH v1 K=4 + fused BP (20+36x5) | 3.05e-04 | 1.91e-05 | 20 | 4.90 | 0.348 | 0.341 | 0.392 | 0.459 | 79,285 | 90,330 | 75,266 |
| LH v2 K=4 + fused BP (20+6x5) | 4.39e-04 | 3.24e-05 | 34 | 4.90 | 0.337 | 0.328 | 0.385 | 0.452 | 80,805 | 90,306 | 70,013 |
| LH v2 K=4 + fused BP (20+36x5) | 2.86e-04 | 2.10e-05 | 22 | 4.90 | 0.360 | 0.351 | 0.403 | 0.498 | 79,229 | 91,226 | 69,751 |

Published (COMPARISON.md) FER at 3.0 / 3.5 dB: BP(50): 1.20e-03 / 1.08e-04; SGT 5x10: 1.51e-03 / 1.30e-04; SGT 5x40: 4.17e-04 / 3.55e-05
