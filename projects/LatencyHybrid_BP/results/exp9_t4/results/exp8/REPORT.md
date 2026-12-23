# Experiment 8: ours vs trained BP-SGT, all on the fused Triton BP, one T4 session, same frames



SGT rows use the final BP-SGT checkpoints (k = 0.5 n, restart every 10 or 40 iterations). Ours: fused SPA for 15 iterations, unsolved frames continue: 5 plain iterations + rounds of 5 with messages kept, K = 4 copies (copy 0 plain BP). All BP is the fused Triton kernel. Equal total BP iterations: cap 50 vs SGT 5x10 / BP(50), cap 200 vs SGT 5x40 / BP(200).



## 5G_BG1_k528_n704

Eval Eb/N0 3.5 and 3.75 dB; B=1 latency and throughput at 3.75 dB. Learned models: LH v1: 8513 params, trained 20.1 min (2701 steps); LH v2: 32819 params, trained 25.0 min (1656 steps)

![pareto](pareto_5G_BG1_k528_n704.png)

| decoder | FER @3.5 | FER @3.75 | frame errors @3.75 | mean iters @3.75 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 8.58e-04 | 1.59e-04 | 167 | 6.28 | 0.330 | 0.316 | 0.374 | 0.519 | 42,969 | 46,940 | 47,122 |
| Fused BP(200) | 4.92e-04 | 7.53e-05 | 79 | 6.29 | 0.339 | 0.331 | 0.375 | 0.465 | 44,263 | 48,107 | 47,998 |
| SGT 5x10 + fused BP | 1.66e-03 | 3.33e-04 | 349 | 6.33 | 0.575 | 0.515 | 0.615 | 3.783 | 13,720 | 33,607 | 33,033 |
| SGT 5x40 + fused BP | 4.84e-04 | 1.04e-04 | 109 | 6.29 | 0.615 | 0.599 | 0.708 | 0.800 | 37,151 | 46,545 | 47,195 |
| LH v1 K=4 + fused BP (20+6x5) | 3.85e-04 | 6.77e-05 | 71 | 6.27 | 0.598 | 0.468 | 0.534 | 0.611 | 42,106 | 47,301 | 44,520 |
| LH v1 K=4 + fused BP (20+36x5) | 2.14e-04 | 3.91e-05 | 41 | 6.28 | 0.490 | 0.477 | 0.537 | 0.583 | 41,289 | 47,114 | 44,067 |
| LH v2 K=4 + fused BP (20+6x5) | 4.27e-04 | 6.68e-05 | 70 | 6.27 | 0.484 | 0.467 | 0.533 | 0.789 | 41,707 | 47,196 | 40,354 |
| LH v2 K=4 + fused BP (20+36x5) | 2.14e-04 | 3.91e-05 | 41 | 6.28 | 0.486 | 0.467 | 0.533 | 0.576 | 42,138 | 46,738 | 40,445 |

Published (COMPARISON.md) FER at 3.5 / 3.75 dB: BP(50): 8.46e-04 / 1.68e-04; SGT 5x10: 1.80e-03 / 3.14e-04; SGT 5x40: 6.55e-04 / 8.10e-05

## 5G_BG1_k1056_n1408

Eval Eb/N0 2.75 and 3.0 dB; B=1 latency and throughput at 3.0 dB. Learned models: LH v1: 8513 params, trained 20.0 min (2399 steps); LH v2: 32819 params, trained 25.0 min (1543 steps)

![pareto](pareto_5G_BG1_k1056_n1408.png)

| decoder | FER @2.75 | FER @3.0 | frame errors @3.0 | mean iters @3.0 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 9.92e-03 | 8.93e-04 | 936 | 9.80 | 0.411 | 0.376 | 0.529 | 0.746 | 17,398 | 15,687 | 15,974 |
| Fused BP(200) | 6.24e-03 | 4.10e-04 | 430 | 9.88 | 0.403 | 0.372 | 0.505 | 0.568 | 17,644 | 15,031 | 15,653 |
| SGT 5x10 + fused BP | 2.19e-02 | 2.54e-03 | 2661 | 11.46 | 1.811 | 0.538 | 4.746 | 8.726 | 1,035 | 989 | 1,052 |
| SGT 5x40 + fused BP | 6.24e-03 | 4.52e-04 | 474 | 9.88 | 0.697 | 0.644 | 0.932 | 1.253 | 16,004 | 10,841 | 12,535 |
| LH v1 K=4 + fused BP (20+6x5) | 6.29e-03 | 4.54e-04 | 476 | 9.79 | 0.641 | 0.499 | 0.600 | 1.801 | 6,714 | 6,227 | 9,021 |
| LH v1 K=4 + fused BP (20+36x5) | 4.30e-03 | 2.41e-04 | 253 | 9.84 | 0.654 | 0.512 | 0.631 | 1.782 | 6,533 | 3,990 | 4,369 |
| LH v2 K=4 + fused BP (20+6x5) | 6.31e-03 | 4.64e-04 | 487 | 9.79 | 0.739 | 0.506 | 0.926 | 2.493 | 3,469 | 2,255 | 3,961 |
| LH v2 K=4 + fused BP (20+36x5) | 4.36e-03 | 2.45e-04 | 257 | 9.84 | 0.720 | 0.511 | 0.633 | 1.888 | 3,503 | 2,139 | 2,699 |

Published (COMPARISON.md) FER at 2.75 / 3.0 dB: BP(50): 1.02e-02 / 1.04e-03; SGT 5x10: 2.24e-02 / 2.26e-03; SGT 5x40: 6.10e-03 / 4.24e-04

## 5G_BG2_k128_n256

Eval Eb/N0 3.0 and 3.5 dB; B=1 latency and throughput at 3.5 dB. Learned models: LH v1: 8401 params, trained 20.0 min (9072 steps); LH v2: 32707 params, trained 25.0 min (5501 steps)

![pareto](pareto_5G_BG2_k128_n256.png)

| decoder | FER @3.0 | FER @3.5 | frame errors @3.5 | mean iters @3.5 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 1.27e-03 | 1.07e-04 | 112 | 4.90 | 0.323 | 0.315 | 0.353 | 0.430 | 82,237 | 87,785 | 86,684 |
| Fused BP(200) | 6.26e-04 | 4.20e-05 | 44 | 4.91 | 0.345 | 0.335 | 0.401 | 0.482 | 77,738 | 88,565 | 84,367 |
| SGT 5x10 + fused BP | 1.53e-03 | 1.55e-04 | 163 | 4.91 | 0.530 | 0.509 | 0.580 | 0.834 | 75,434 | 74,066 | 71,388 |
| SGT 5x40 + fused BP | 4.77e-04 | 3.34e-05 | 35 | 4.91 | 0.605 | 0.592 | 0.679 | 0.738 | 60,218 | 86,532 | 78,614 |
| LH v1 K=4 + fused BP (20+6x5) | 5.15e-04 | 4.39e-05 | 46 | 4.90 | 0.539 | 0.466 | 0.533 | 0.649 | 68,495 | 88,022 | 74,210 |
| LH v1 K=4 + fused BP (20+36x5) | 3.20e-04 | 2.19e-05 | 23 | 4.90 | 0.532 | 0.479 | 0.877 | 1.006 | 65,817 | 87,899 | 73,549 |
| LH v2 K=4 + fused BP (20+6x5) | 4.43e-04 | 3.34e-05 | 35 | 4.90 | 0.474 | 0.464 | 0.526 | 0.587 | 68,044 | 86,853 | 68,338 |
| LH v2 K=4 + fused BP (20+36x5) | 2.86e-04 | 2.00e-05 | 21 | 4.90 | 0.527 | 0.505 | 0.642 | 0.974 | 68,314 | 87,678 | 68,477 |

Published (COMPARISON.md) FER at 3.0 / 3.5 dB: BP(50): 1.20e-03 / 1.08e-04; SGT 5x10: 1.51e-03 / 1.30e-04; SGT 5x40: 4.17e-04 / 3.55e-05
