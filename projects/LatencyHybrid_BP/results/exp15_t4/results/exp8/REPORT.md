# Experiment 8: ours vs trained BP-SGT, all on the fused Triton BP, one T4 session, same frames



SGT rows use the final BP-SGT checkpoints (k = 0.5 n, restart every 10 or 40 iterations). Ours: fused SPA for 15 iterations, unsolved frames continue: 5 plain iterations + rounds of 5 with messages kept, K = 4 copies (copy 0 plain BP). All BP is the fused Triton kernel. Equal total BP iterations: cap 50 vs SGT 5x10 / BP(50), cap 200 vs SGT 5x40 / BP(200).



## 5G_BG1_k528_n704

Eval Eb/N0 3.5 and 3.75 dB; B=1 latency and throughput at 3.75 dB. Learned models: neural layered SPA: 1230 params, trained 15.0 min (5255 steps); LH v1: 8513 params, trained 20.1 min (3701 steps)

![pareto](pareto_5G_BG1_k528_n704.png)

| decoder | FER @3.5 | FER @3.75 | frame errors @3.75 | mean iters @3.75 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP(50) original (common.bp) | 8.85e-04 | 1.07e-04 | 14 | 6.27 | 4.388 | 4.201 | 6.039 | 7.839 | 6,573 | 35,179 | 41,749 |
| SGT 5x10 original decoder | 1.30e-03 | 3.81e-04 | 50 | 6.34 | 4.912 | 4.655 | 6.513 | 14.995 | 3,605 | 24,209 | 25,937 |
| Fused BP(50) | 8.62e-04 | 1.60e-04 | 168 | 6.28 | 0.334 | 0.323 | 0.381 | 0.468 | 45,281 | 46,713 | 47,356 |
| Fused BP(200) | 4.62e-04 | 7.15e-05 | 75 | 6.29 | 0.343 | 0.329 | 0.413 | 0.546 | 44,281 | 49,383 | 48,662 |
| Persistent layered BP(25) warps=16 | 7.82e-04 | 1.57e-04 | 165 | 3.35 | 0.194 | 0.189 | 0.260 | 0.329 | 179,261 | 399,052 | 335,664 |
| Persistent layered BP(25) warps=16 reused buffers | 7.82e-04 | 1.57e-04 | 165 | 3.35 | 0.172 | 0.167 | 0.221 | 0.276 | 192,215 | 420,703 | 331,894 |
| Persistent layered BP(100) warps=16 | 2.94e-04 | 5.63e-05 | 59 | 3.36 | 0.190 | 0.185 | 0.237 | 0.285 | 178,210 | 413,956 | 328,602 |
| Persistent layered BP(100) warps=16 reused buffers | 2.94e-04 | 5.63e-05 | 59 | 3.36 | 0.171 | 0.166 | 0.224 | 0.273 | 192,451 | 419,976 | 332,885 |
| SGT 5x10 + fused BP | 1.66e-03 | 3.33e-04 | 349 | 6.33 | 0.528 | 0.482 | 0.555 | 3.694 | 13,816 | 34,827 | 33,656 |
| SGT 5x40 + fused BP | 4.92e-04 | 9.92e-05 | 104 | 6.29 | 0.483 | 0.480 | 0.543 | 0.606 | 41,076 | 48,173 | 48,198 |
| LH v1 K=4 + persistent layered front (7+3+5x3) | 4.77e-04 | 6.48e-05 | 68 | 3.43 | 0.262 | 0.254 | 0.327 | 0.384 | 140,562 | 259,448 | 184,305 |
| LH v1 exp13 path (7+3+5x3) | 4.77e-04 | 6.48e-05 | 68 | 3.43 | 0.332 | 0.326 | 0.401 | 0.453 | 120,355 | 254,591 | 187,767 |
| LH v1 K=4 + persistent layered front (7+3+30x3) | 3.59e-04 | 5.15e-05 | 54 | 3.43 | 0.269 | 0.261 | 0.336 | 0.387 | 139,149 | 258,713 | 141,949 |
| LH v1 exp13 path (7+3+30x3) | 3.55e-04 | 5.15e-05 | 54 | 3.43 | 0.343 | 0.334 | 0.414 | 0.499 | 119,120 | 239,255 | 141,011 |
| Persistent layered SPA(25) w16 | 7.82e-04 | 1.57e-04 | 165 | 3.35 | 0.175 | 0.168 | 0.222 | 0.277 | 189,197 | 407,652 | 326,831 |
| Persistent neural layered SPA(25) w16 | 6.94e-04 | 9.63e-05 | 101 | 3.43 | 0.215 | 0.205 | 0.275 | 0.331 | 155,382 | 246,790 | 235,734 |
| Persistent layered SPA(100) w16 | 2.94e-04 | 5.63e-05 | 59 | 3.36 | 0.182 | 0.174 | 0.245 | 0.335 | 191,008 | 415,754 | 330,488 |
| Persistent neural layered SPA(100) w16 | 6.10e-04 | 8.01e-05 | 84 | 3.43 | 0.214 | 0.203 | 0.277 | 0.327 | 156,640 | 254,042 | 222,548 |

Published (COMPARISON.md) FER at 3.5 / 3.75 dB: BP(50): 8.46e-04 / 1.68e-04; SGT 5x10: 1.80e-03 / 3.14e-04; SGT 5x40: 6.55e-04 / 8.10e-05

## 5G_BG1_k1056_n1408

Eval Eb/N0 2.75 and 3.0 dB; B=1 latency and throughput at 3.0 dB. Learned models: neural layered SPA: 1230 params, trained 15.0 min (5240 steps); LH v1: 8513 params, trained 20.0 min (3545 steps)

![pareto](pareto_5G_BG1_k1056_n1408.png)

| decoder | FER @2.75 | FER @3.0 | frame errors @3.0 | mean iters @3.0 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP(50) original (common.bp) | 9.89e-03 | 7.40e-04 | 97 | 9.80 | 6.617 | 6.296 | 9.333 | 12.893 | 3,124 | 10,996 | 14,194 |
| SGT 5x10 original decoder | 2.20e-02 | 2.89e-03 | 379 | 11.48 | 9.633 | 6.829 | 17.981 | 28.551 | 783 | 998 | 1,061 |
| Fused BP(50) | 9.92e-03 | 8.91e-04 | 934 | 9.80 | 0.390 | 0.358 | 0.492 | 0.569 | 17,686 | 15,743 | 16,069 |
| Fused BP(200) | 6.29e-03 | 3.97e-04 | 416 | 9.88 | 0.393 | 0.363 | 0.494 | 0.578 | 18,283 | 15,205 | 15,799 |
| Persistent layered BP(25) warps=16 | 9.26e-03 | 8.41e-04 | 882 | 5.24 | 0.381 | 0.357 | 0.512 | 0.659 | 50,881 | 108,192 | 124,526 |
| Persistent layered BP(25) warps=16 reused buffers | 9.26e-03 | 8.41e-04 | 882 | 5.24 | 0.356 | 0.333 | 0.493 | 0.648 | 52,058 | 113,991 | 124,179 |
| Persistent layered BP(100) warps=16 | 5.01e-03 | 3.07e-04 | 322 | 5.27 | 0.378 | 0.355 | 0.512 | 0.672 | 51,058 | 87,803 | 111,966 |
| Persistent layered BP(100) warps=16 reused buffers | 5.01e-03 | 3.07e-04 | 322 | 5.27 | 0.356 | 0.332 | 0.504 | 0.662 | 51,280 | 88,992 | 111,462 |
| SGT 5x10 + fused BP | 2.18e-02 | 2.54e-03 | 2664 | 11.46 | 1.797 | 0.509 | 4.768 | 8.770 | 1,052 | 1,030 | 1,100 |
| SGT 5x40 + fused BP | 6.27e-03 | 4.54e-04 | 476 | 9.88 | 0.520 | 0.497 | 0.632 | 0.753 | 17,047 | 10,929 | 12,697 |
| LH v1 K=4 + persistent layered front (7+3+5x3) | 9.24e-03 | 6.36e-04 | 667 | 5.56 | 0.609 | 0.436 | 1.487 | 3.794 | 13,044 | 26,143 | 26,453 |
| LH v1 exp13 path (7+3+5x3) | 9.24e-03 | 6.36e-04 | 667 | 5.56 | 0.680 | 0.509 | 1.462 | 3.932 | 13,179 | 25,496 | 26,485 |
| LH v1 K=4 + persistent layered front (7+3+30x3) | 7.13e-03 | 4.15e-04 | 435 | 5.59 | 0.611 | 0.438 | 1.474 | 3.675 | 13,160 | 21,370 | 24,613 |
| LH v1 exp13 path (7+3+30x3) | 7.13e-03 | 4.16e-04 | 436 | 5.59 | 0.670 | 0.510 | 1.455 | 3.820 | 13,429 | 21,770 | 24,822 |
| Persistent layered SPA(25) w16 | 9.26e-03 | 8.41e-04 | 882 | 5.24 | 0.356 | 0.333 | 0.491 | 0.642 | 52,051 | 114,029 | 123,092 |
| Persistent neural layered SPA(25) w16 | 1.26e-02 | 9.15e-04 | 959 | 5.53 | 0.404 | 0.380 | 0.561 | 0.721 | 49,320 | 86,873 | 93,577 |
| Persistent layered SPA(100) w16 | 5.01e-03 | 3.07e-04 | 322 | 5.27 | 0.355 | 0.332 | 0.485 | 0.641 | 52,094 | 92,423 | 113,094 |
| Persistent neural layered SPA(100) w16 | 1.10e-02 | 7.42e-04 | 778 | 5.59 | 0.400 | 0.375 | 0.549 | 0.708 | 49,859 | 66,136 | 85,957 |

Published (COMPARISON.md) FER at 2.75 / 3.0 dB: BP(50): 1.02e-02 / 1.04e-03; SGT 5x10: 2.24e-02 / 2.26e-03; SGT 5x40: 6.10e-03 / 4.24e-04

## 5G_BG2_k128_n256

Eval Eb/N0 3.0 and 3.5 dB; B=1 latency and throughput at 3.5 dB. Learned models: neural layered SPA: 590 params, trained 15.0 min (6687 steps); LH v1: 8401 params, trained 20.0 min (6901 steps)

![pareto](pareto_5G_BG2_k128_n256.png)

| decoder | FER @3.0 | FER @3.5 | frame errors @3.5 | mean iters @3.5 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP(50) original (common.bp) | 1.33e-03 | 9.16e-05 | 12 | 4.90 | 3.429 | 3.382 | 4.860 | 5.965 | 10,581 | 73,414 | 76,939 |
| SGT 5x10 original decoder | 1.50e-03 | 1.07e-04 | 14 | 4.91 | 3.914 | 3.810 | 5.588 | 6.501 | 9,289 | 47,901 | 58,872 |
| Fused BP(50) | 1.27e-03 | 1.07e-04 | 112 | 4.90 | 0.335 | 0.327 | 0.384 | 0.437 | 80,859 | 86,792 | 86,847 |
| Fused BP(200) | 6.22e-04 | 4.29e-05 | 45 | 4.91 | 0.331 | 0.322 | 0.386 | 0.456 | 77,845 | 86,315 | 84,036 |
| Persistent layered BP(25) warps=16 | 1.10e-03 | 9.73e-05 | 102 | 2.86 | 0.134 | 0.128 | 0.170 | 0.258 | 449,031 | 1,424,372 | 1,498,873 |
| Persistent layered BP(25) warps=16 reused buffers | 1.10e-03 | 9.73e-05 | 102 | 2.86 | 0.106 | 0.104 | 0.131 | 0.149 | 518,091 | 1,396,826 | 1,663,143 |
| Persistent layered BP(100) warps=16 | 4.35e-04 | 2.77e-05 | 29 | 2.86 | 0.124 | 0.121 | 0.147 | 0.159 | 440,809 | 1,407,984 | 1,379,070 |
| Persistent layered BP(100) warps=16 reused buffers | 4.35e-04 | 2.77e-05 | 29 | 2.86 | 0.107 | 0.103 | 0.130 | 0.203 | 524,545 | 1,472,095 | 1,602,630 |
| SGT 5x10 + fused BP | 1.56e-03 | 1.54e-04 | 162 | 4.91 | 0.456 | 0.441 | 0.506 | 0.597 | 69,185 | 74,235 | 72,653 |
| SGT 5x40 + fused BP | 4.84e-04 | 2.96e-05 | 31 | 4.90 | 0.455 | 0.449 | 0.515 | 0.583 | 66,243 | 88,227 | 75,215 |
| LH v1 K=4 + persistent layered front (7+3+5x3) | 6.64e-04 | 5.72e-05 | 60 | 2.92 | 0.150 | 0.147 | 0.180 | 0.196 | 357,342 | 1,326,887 | 649,204 |
| LH v1 exp13 path (7+3+5x3) | 6.64e-04 | 5.72e-05 | 60 | 2.92 | 0.234 | 0.230 | 0.266 | 0.305 | 272,293 | 1,205,306 | 641,596 |
| LH v1 K=4 + persistent layered front (7+3+30x3) | 5.95e-04 | 4.96e-05 | 52 | 2.93 | 0.158 | 0.154 | 0.196 | 0.256 | 376,396 | 1,342,737 | 671,503 |
| LH v1 exp13 path (7+3+30x3) | 5.95e-04 | 4.96e-05 | 52 | 2.93 | 0.255 | 0.247 | 0.303 | 0.485 | 224,385 | 1,217,502 | 657,452 |
| Persistent layered SPA(25) w16 | 1.10e-03 | 9.73e-05 | 102 | 2.86 | 0.103 | 0.099 | 0.126 | 0.179 | 504,209 | 1,484,703 | 1,406,944 |
| Persistent neural layered SPA(25) w16 | 1.26e-03 | 1.10e-04 | 115 | 2.92 | 0.107 | 0.103 | 0.132 | 0.224 | 517,397 | 1,432,633 | 1,419,433 |
| Persistent layered SPA(100) w16 | 4.35e-04 | 2.77e-05 | 29 | 2.86 | 0.109 | 0.105 | 0.136 | 0.174 | 532,648 | 1,483,211 | 1,570,075 |
| Persistent neural layered SPA(100) w16 | 1.22e-03 | 1.03e-04 | 108 | 2.93 | 0.106 | 0.102 | 0.130 | 0.156 | 516,823 | 1,430,730 | 1,510,619 |

Published (COMPARISON.md) FER at 3.0 / 3.5 dB: BP(50): 1.20e-03 / 1.08e-04; SGT 5x10: 1.51e-03 / 1.30e-04; SGT 5x40: 4.17e-04 / 3.55e-05
