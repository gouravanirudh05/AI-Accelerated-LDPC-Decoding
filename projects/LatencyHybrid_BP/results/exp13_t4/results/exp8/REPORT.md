# Experiment 8: ours vs trained BP-SGT, all on the fused Triton BP, one T4 session, same frames



SGT rows use the final BP-SGT checkpoints (k = 0.5 n, restart every 10 or 40 iterations). Ours: fused SPA for 15 iterations, unsolved frames continue: 5 plain iterations + rounds of 5 with messages kept, K = 4 copies (copy 0 plain BP). All BP is the fused Triton kernel. Equal total BP iterations: cap 50 vs SGT 5x10 / BP(50), cap 200 vs SGT 5x40 / BP(200).



## 5G_BG1_k528_n704

Eval Eb/N0 3.5 and 3.75 dB; B=1 latency and throughput at 3.75 dB. Learned models: LH v1: 8513 params, trained 20.0 min (3876 steps); LH v2: 32819 params, trained 25.0 min (1898 steps)

![pareto](pareto_5G_BG1_k528_n704.png)

| decoder | FER @3.5 | FER @3.75 | frame errors @3.75 | mean iters @3.75 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 8.58e-04 | 1.59e-04 | 167 | 6.28 | 0.341 | 0.329 | 0.411 | 0.482 | 45,223 | 51,707 | 51,479 |
| Fused BP(200) | 4.88e-04 | 7.92e-05 | 83 | 6.29 | 0.338 | 0.326 | 0.385 | 0.524 | 44,828 | 48,995 | 49,034 |
| Persistent layered BP(25) warps=16 | 7.82e-04 | 1.57e-04 | 165 | 3.35 | 0.210 | 0.203 | 0.261 | 0.326 | 170,031 | 406,004 | 329,566 |
| Persistent layered BP(100) warps=16 | 2.94e-04 | 5.63e-05 | 59 | 3.36 | 0.214 | 0.205 | 0.283 | 0.372 | 169,711 | 408,067 | 332,242 |
| LH v1 K=4 + persistent layered front (7+3+5x3) | 5.23e-04 | 9.92e-05 | 104 | 3.35 | 0.313 | 0.300 | 0.357 | 0.417 | 136,969 | 397,002 | 241,770 |
| LH v1 exp12 path (4-warp front, PyTorch tail) (7+3+5x3) | 5.26e-04 | 1.00e-04 | 105 | 3.35 | 0.496 | 0.412 | 0.601 | 0.682 | 114,862 | 446,112 | 135,900 |
| LH v1 K=4 + persistent layered front (7+3+30x3) | 1.64e-04 | 3.91e-05 | 41 | 3.36 | 0.323 | 0.309 | 0.365 | 0.415 | 131,990 | 380,585 | 214,817 |
| LH v2 K=4 + persistent layered front (7+3+5x3) | 5.23e-04 | 1.04e-04 | 109 | 3.35 | 0.316 | 0.302 | 0.357 | 0.441 | 133,516 | 393,868 | 160,030 |
| LH v2 K=4 + persistent layered front (7+3+30x3) | 1.72e-04 | 3.91e-05 | 41 | 3.36 | 0.322 | 0.306 | 0.362 | 0.449 | 131,250 | 372,205 | 147,925 |

Published (COMPARISON.md) FER at 3.5 / 3.75 dB: BP(50): 8.46e-04 / 1.68e-04; SGT 5x10: 1.80e-03 / 3.14e-04; SGT 5x40: 6.55e-04 / 8.10e-05

## 5G_BG1_k1056_n1408

Eval Eb/N0 2.75 and 3.0 dB; B=1 latency and throughput at 3.0 dB. Learned models: LH v1: 8513 params, trained 20.0 min (3584 steps); LH v2: 32819 params, trained 25.0 min (1821 steps)

![pareto](pareto_5G_BG1_k1056_n1408.png)

| decoder | FER @2.75 | FER @3.0 | frame errors @3.0 | mean iters @3.0 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 9.92e-03 | 8.91e-04 | 934 | 9.80 | 0.384 | 0.352 | 0.473 | 0.552 | 18,433 | 16,574 | 16,883 |
| Fused BP(200) | 6.30e-03 | 4.11e-04 | 431 | 9.88 | 0.387 | 0.360 | 0.486 | 0.566 | 18,307 | 15,856 | 16,548 |
| Persistent layered BP(25) warps=16 | 9.26e-03 | 8.41e-04 | 882 | 5.24 | 0.398 | 0.377 | 0.535 | 0.677 | 50,612 | 121,785 | 129,591 |
| Persistent layered BP(100) warps=16 | 5.01e-03 | 3.07e-04 | 322 | 5.27 | 0.397 | 0.375 | 0.536 | 0.682 | 50,347 | 91,192 | 117,429 |
| LH v1 K=4 + persistent layered front (7+3+5x3) | 6.23e-03 | 4.31e-04 | 452 | 5.23 | 0.575 | 0.478 | 0.723 | 1.565 | 11,615 | 44,261 | 49,073 |
| LH v1 exp12 path (4-warp front, PyTorch tail) (7+3+5x3) | 6.25e-03 | 4.30e-04 | 451 | 5.23 | 1.156 | 0.821 | 1.318 | 4.460 | 3,958 | 23,873 | 32,444 |
| LH v1 K=4 + persistent layered front (7+3+30x3) | 3.69e-03 | 1.72e-04 | 180 | 5.25 | 0.588 | 0.489 | 0.740 | 1.665 | 11,342 | 33,242 | 43,574 |
| LH v2 K=4 + persistent layered front (7+3+5x3) | 6.58e-03 | 4.85e-04 | 509 | 5.23 | 0.610 | 0.481 | 0.722 | 1.948 | 5,357 | 11,265 | 11,419 |
| LH v2 K=4 + persistent layered front (7+3+30x3) | 3.64e-03 | 1.88e-04 | 197 | 5.25 | 0.614 | 0.484 | 0.721 | 1.548 | 5,377 | 11,112 | 11,211 |

Published (COMPARISON.md) FER at 2.75 / 3.0 dB: BP(50): 1.02e-02 / 1.04e-03; SGT 5x10: 2.24e-02 / 2.26e-03; SGT 5x40: 6.10e-03 / 4.24e-04

## 5G_BG2_k128_n256

Eval Eb/N0 3.0 and 3.5 dB; B=1 latency and throughput at 3.5 dB. Learned models: LH v1: 8401 params, trained 20.0 min (7188 steps); LH v2: 32707 params, trained 25.0 min (5776 steps)

![pareto](pareto_5G_BG2_k128_n256.png)

| decoder | FER @3.0 | FER @3.5 | frame errors @3.5 | mean iters @3.5 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 1.27e-03 | 1.07e-04 | 112 | 4.90 | 0.350 | 0.338 | 0.406 | 0.607 | 80,729 | 92,367 | 90,795 |
| Fused BP(200) | 6.18e-04 | 4.29e-05 | 45 | 4.91 | 0.326 | 0.316 | 0.373 | 0.448 | 81,757 | 92,040 | 87,890 |
| Persistent layered BP(25) warps=16 | 1.10e-03 | 9.73e-05 | 102 | 2.86 | 0.142 | 0.134 | 0.173 | 0.195 | 410,047 | 1,450,951 | 1,493,379 |
| Persistent layered BP(100) warps=16 | 4.35e-04 | 2.77e-05 | 29 | 2.86 | 0.146 | 0.139 | 0.176 | 0.204 | 391,966 | 1,357,098 | 1,574,596 |
| LH v1 K=4 + persistent layered front (7+3+5x3) | 5.23e-04 | 4.20e-05 | 44 | 2.86 | 0.253 | 0.243 | 0.287 | 0.343 | 259,562 | 1,291,371 | 608,490 |
| LH v1 exp12 path (4-warp front, PyTorch tail) (7+3+5x3) | 5.26e-04 | 4.10e-05 | 43 | 2.86 | 0.263 | 0.255 | 0.299 | 0.333 | 252,376 | 1,868,066 | 251,068 |
| LH v1 K=4 + persistent layered front (7+3+30x3) | 2.52e-04 | 1.72e-05 | 18 | 2.86 | 0.268 | 0.263 | 0.299 | 0.347 | 238,827 | 1,269,136 | 604,411 |
| LH v2 K=4 + persistent layered front (7+3+5x3) | 6.37e-04 | 5.25e-05 | 55 | 2.86 | 0.262 | 0.253 | 0.303 | 0.516 | 248,911 | 1,278,213 | 468,037 |
| LH v2 K=4 + persistent layered front (7+3+30x3) | 2.63e-04 | 1.72e-05 | 18 | 2.86 | 0.273 | 0.266 | 0.315 | 0.408 | 224,574 | 1,236,767 | 460,782 |

Published (COMPARISON.md) FER at 3.0 / 3.5 dB: BP(50): 1.20e-03 / 1.08e-04; SGT 5x10: 1.51e-03 / 1.30e-04; SGT 5x40: 4.17e-04 / 3.55e-05
