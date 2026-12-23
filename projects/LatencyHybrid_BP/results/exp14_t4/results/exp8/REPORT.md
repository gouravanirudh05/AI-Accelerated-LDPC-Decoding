# Experiment 8: ours vs trained BP-SGT, all on the fused Triton BP, one T4 session, same frames



SGT rows use the final BP-SGT checkpoints (k = 0.5 n, restart every 10 or 40 iterations). Ours: fused SPA for 15 iterations, unsolved frames continue: 5 plain iterations + rounds of 5 with messages kept, K = 4 copies (copy 0 plain BP). All BP is the fused Triton kernel. Equal total BP iterations: cap 50 vs SGT 5x10 / BP(50), cap 200 vs SGT 5x40 / BP(200).



## 5G_BG1_k528_n704

Eval Eb/N0 3.5 and 3.75 dB; B=1 latency and throughput at 3.75 dB. Learned models: LH v1: 8513 params, trained 20.0 min (3876 steps); LH v2: 32819 params, trained 25.0 min (1898 steps)

![pareto](pareto_5G_BG1_k528_n704.png)

| decoder | FER @3.5 | FER @3.75 | frame errors @3.75 | mean iters @3.75 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 8.66e-04 | 1.60e-04 | 168 | 6.28 | 0.372 | 0.358 | 0.462 | 0.604 | 41,500 | 52,167 | 51,974 |
| Fused BP(200) | 4.35e-04 | 8.11e-05 | 85 | 6.29 | 0.368 | 0.356 | 0.416 | 0.586 | 43,453 | 50,531 | 49,919 |
| Persistent layered BP(25) warps=16 | 7.82e-04 | 1.57e-04 | 165 | 3.35 | 0.198 | 0.195 | 0.255 | 0.325 | 177,961 | 413,350 | 342,414 |
| Persistent layered BP(25) warps=16 reused buffers | 7.82e-04 | 1.57e-04 | 165 | 3.35 | 0.171 | 0.165 | 0.224 | 0.273 | 193,172 | 422,700 | 338,150 |
| Persistent layered BP(100) warps=16 | 2.94e-04 | 5.63e-05 | 59 | 3.36 | 0.193 | 0.187 | 0.239 | 0.300 | 175,672 | 420,204 | 336,016 |
| Persistent layered BP(100) warps=16 reused buffers | 2.94e-04 | 5.63e-05 | 59 | 3.36 | 0.169 | 0.163 | 0.216 | 0.264 | 193,681 | 423,867 | 335,436 |
| LH v1 K=4 + persistent layered front (7+3+5x3) | 5.23e-04 | 9.92e-05 | 104 | 3.35 | 0.224 | 0.209 | 0.267 | 0.329 | 169,322 | 396,816 | 240,180 |
| LH v1 exp13 path (7+3+5x3) | 5.23e-04 | 9.92e-05 | 104 | 3.35 | 0.304 | 0.289 | 0.350 | 0.403 | 140,299 | 381,234 | 245,835 |
| LH v1 K=4 + persistent layered front (7+3+30x3) | 1.53e-04 | 3.91e-05 | 41 | 3.36 | 0.228 | 0.214 | 0.267 | 0.324 | 169,265 | 401,234 | 218,661 |
| LH v1 exp13 path (7+3+30x3) | 1.34e-04 | 3.91e-05 | 41 | 3.36 | 0.307 | 0.293 | 0.345 | 0.389 | 139,688 | 384,412 | 220,232 |
| LH v2 K=4 + persistent layered front (7+3+5x3) | 5.23e-04 | 1.04e-04 | 109 | 3.35 | 0.224 | 0.208 | 0.267 | 0.324 | 170,887 | 413,621 | 160,999 |
| LH v2 K=4 + persistent layered front (7+3+30x3) | 1.68e-04 | 3.62e-05 | 38 | 3.36 | 0.234 | 0.217 | 0.272 | 0.320 | 129,565 | 411,204 | 149,054 |

Published (COMPARISON.md) FER at 3.5 / 3.75 dB: BP(50): 8.46e-04 / 1.68e-04; SGT 5x10: 1.80e-03 / 3.14e-04; SGT 5x40: 6.55e-04 / 8.10e-05

## 5G_BG1_k1056_n1408

Eval Eb/N0 2.75 and 3.0 dB; B=1 latency and throughput at 3.0 dB. Learned models: LH v1: 8513 params, trained 20.0 min (3584 steps); LH v2: 32819 params, trained 25.0 min (1821 steps)

![pareto](pareto_5G_BG1_k1056_n1408.png)

| decoder | FER @2.75 | FER @3.0 | frame errors @3.0 | mean iters @3.0 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 9.92e-03 | 8.92e-04 | 935 | 9.80 | 0.427 | 0.391 | 0.539 | 0.733 | 17,812 | 16,527 | 16,843 |
| Fused BP(200) | 6.39e-03 | 4.07e-04 | 427 | 9.88 | 0.420 | 0.387 | 0.526 | 0.621 | 18,167 | 15,822 | 16,545 |
| Persistent layered BP(25) warps=16 | 9.26e-03 | 8.41e-04 | 882 | 5.24 | 0.381 | 0.360 | 0.523 | 0.678 | 50,803 | 123,469 | 130,795 |
| Persistent layered BP(25) warps=16 reused buffers | 9.26e-03 | 8.41e-04 | 882 | 5.24 | 0.353 | 0.332 | 0.482 | 0.635 | 51,836 | 124,088 | 130,587 |
| Persistent layered BP(100) warps=16 | 5.01e-03 | 3.07e-04 | 322 | 5.27 | 0.396 | 0.377 | 0.542 | 0.670 | 50,954 | 92,702 | 118,575 |
| Persistent layered BP(100) warps=16 reused buffers | 5.01e-03 | 3.07e-04 | 322 | 5.27 | 0.354 | 0.332 | 0.491 | 0.632 | 52,025 | 93,795 | 118,483 |
| LH v1 K=4 + persistent layered front (7+3+5x3) | 6.23e-03 | 4.31e-04 | 452 | 5.23 | 0.498 | 0.386 | 0.667 | 1.782 | 11,063 | 44,416 | 49,065 |
| LH v1 exp13 path (7+3+5x3) | 6.23e-03 | 4.31e-04 | 452 | 5.23 | 0.575 | 0.472 | 0.719 | 1.723 | 11,079 | 44,838 | 49,390 |
| LH v1 K=4 + persistent layered front (7+3+30x3) | 3.68e-03 | 1.79e-04 | 188 | 5.25 | 0.504 | 0.390 | 0.642 | 1.683 | 11,074 | 33,424 | 43,733 |
| LH v1 exp13 path (7+3+30x3) | 3.64e-03 | 1.81e-04 | 190 | 5.25 | 0.576 | 0.476 | 0.739 | 1.614 | 11,065 | 33,691 | 43,599 |
| LH v2 K=4 + persistent layered front (7+3+5x3) | 6.58e-03 | 4.84e-04 | 508 | 5.23 | 0.525 | 0.382 | 0.653 | 1.683 | 5,292 | 11,332 | 11,377 |
| LH v2 K=4 + persistent layered front (7+3+30x3) | 3.67e-03 | 1.85e-04 | 194 | 5.25 | 0.536 | 0.392 | 0.648 | 1.681 | 5,275 | 11,115 | 11,207 |

Published (COMPARISON.md) FER at 2.75 / 3.0 dB: BP(50): 1.02e-02 / 1.04e-03; SGT 5x10: 2.24e-02 / 2.26e-03; SGT 5x40: 6.10e-03 / 4.24e-04

## 5G_BG2_k128_n256

Eval Eb/N0 3.0 and 3.5 dB; B=1 latency and throughput at 3.5 dB. Learned models: LH v1: 8401 params, trained 20.0 min (7188 steps); LH v2: 32707 params, trained 25.0 min (5776 steps)

![pareto](pareto_5G_BG2_k128_n256.png)

| decoder | FER @3.0 | FER @3.5 | frame errors @3.5 | mean iters @3.5 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 1.27e-03 | 1.07e-04 | 112 | 4.90 | 0.349 | 0.338 | 0.387 | 0.504 | 77,189 | 90,003 | 90,760 |
| Fused BP(200) | 6.37e-04 | 4.29e-05 | 45 | 4.91 | 0.358 | 0.348 | 0.394 | 0.541 | 76,536 | 91,600 | 87,768 |
| Persistent layered BP(25) warps=16 | 1.10e-03 | 9.73e-05 | 102 | 2.86 | 0.132 | 0.127 | 0.163 | 0.213 | 429,934 | 1,418,481 | 1,386,988 |
| Persistent layered BP(25) warps=16 reused buffers | 1.10e-03 | 9.73e-05 | 102 | 2.86 | 0.106 | 0.101 | 0.129 | 0.202 | 496,195 | 1,475,011 | 1,512,932 |
| Persistent layered BP(100) warps=16 | 4.35e-04 | 2.77e-05 | 29 | 2.86 | 0.131 | 0.127 | 0.159 | 0.177 | 429,555 | 1,423,509 | 1,589,240 |
| Persistent layered BP(100) warps=16 reused buffers | 4.35e-04 | 2.77e-05 | 29 | 2.86 | 0.106 | 0.103 | 0.131 | 0.168 | 512,135 | 1,476,863 | 1,474,049 |
| LH v1 K=4 + persistent layered front (7+3+5x3) | 5.23e-04 | 4.20e-05 | 44 | 2.86 | 0.152 | 0.149 | 0.178 | 0.194 | 393,953 | 1,380,911 | 580,980 |
| LH v1 exp13 path (7+3+5x3) | 5.23e-04 | 4.20e-05 | 44 | 2.86 | 0.253 | 0.247 | 0.286 | 0.381 | 254,487 | 1,244,425 | 596,322 |
| LH v1 K=4 + persistent layered front (7+3+30x3) | 2.48e-04 | 1.62e-05 | 17 | 2.86 | 0.162 | 0.158 | 0.187 | 0.206 | 353,362 | 1,373,554 | 591,178 |
| LH v1 exp13 path (7+3+30x3) | 2.67e-04 | 1.62e-05 | 17 | 2.86 | 0.302 | 0.272 | 0.540 | 0.586 | 140,651 | 1,125,396 | 581,241 |
| LH v2 K=4 + persistent layered front (7+3+5x3) | 6.37e-04 | 5.25e-05 | 55 | 2.86 | 0.150 | 0.146 | 0.176 | 0.212 | 375,743 | 1,410,730 | 452,242 |
| LH v2 K=4 + persistent layered front (7+3+30x3) | 2.59e-04 | 1.72e-05 | 18 | 2.86 | 0.164 | 0.158 | 0.195 | 0.277 | 354,675 | 1,370,573 | 449,743 |

Published (COMPARISON.md) FER at 3.0 / 3.5 dB: BP(50): 1.20e-03 / 1.08e-04; SGT 5x10: 1.51e-03 / 1.30e-04; SGT 5x40: 4.17e-04 / 3.55e-05
