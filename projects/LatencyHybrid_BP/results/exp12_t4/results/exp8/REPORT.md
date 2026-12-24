# Experiment 8: ours vs trained BP-SGT, all on the fused Triton BP, one T4 session, same frames



SGT rows use the final BP-SGT checkpoints (k = 0.5 n, restart every 10 or 40 iterations). Ours: fused SPA for 15 iterations, unsolved frames continue: 5 plain iterations + rounds of 5 with messages kept, K = 4 copies (copy 0 plain BP). All BP is the fused Triton kernel. Equal total BP iterations: cap 50 vs SGT 5x10 / BP(50), cap 200 vs SGT 5x40 / BP(200).



## 5G_BG1_k528_n704

Eval Eb/N0 3.5 and 3.75 dB; B=1 latency and throughput at 3.75 dB. Learned models: LH v1: 8513 params, trained 20.0 min (3876 steps); LH v2: 32819 params, trained 25.0 min (1898 steps)

![pareto](pareto_5G_BG1_k528_n704.png)

| decoder | FER @3.5 | FER @3.75 | frame errors @3.75 | mean iters @3.75 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 8.58e-04 | 1.60e-04 | 168 | 6.28 | 0.331 | 0.321 | 0.385 | 0.553 | 45,134 | 49,812 | 51,273 |
| Fused BP(200) | 4.73e-04 | 7.63e-05 | 80 | 6.29 | 0.341 | 0.330 | 0.396 | 0.536 | 45,282 | 51,216 | 52,040 |
| Persistent layered BP(25) warps=4 | 7.82e-04 | 1.57e-04 | 165 | 3.35 | 0.298 | 0.283 | 0.382 | 0.474 | 138,397 | 482,859 | 390,316 |
| Persistent layered BP(100) warps=4 | 2.94e-04 | 5.63e-05 | 59 | 3.36 | 0.296 | 0.282 | 0.375 | 0.456 | 139,713 | 483,529 | 379,527 |
| Persistent layered BP(25) warps=8 | 7.82e-04 | 1.57e-04 | 165 | 3.35 | 0.231 | 0.223 | 0.289 | 0.346 | 180,156 | 512,587 | 400,658 |
| Persistent layered BP(100) warps=8 | 2.94e-04 | 5.63e-05 | 59 | 3.36 | 0.232 | 0.221 | 0.293 | 0.369 | 180,697 | 514,540 | 407,001 |
| Persistent layered BP(25) warps=16 | 7.82e-04 | 1.57e-04 | 165 | 3.35 | 0.205 | 0.198 | 0.250 | 0.304 | 171,729 | 406,049 | 347,325 |
| Persistent layered BP(100) warps=16 | 2.94e-04 | 5.63e-05 | 59 | 3.36 | 0.209 | 0.201 | 0.263 | 0.316 | 172,221 | 411,928 | 340,841 |
| LH v1 K=4 + persistent layered front (7+3+5x3) | 5.26e-04 | 1.00e-04 | 105 | 3.35 | 0.457 | 0.390 | 0.537 | 0.623 | 109,576 | 440,432 | 138,907 |
| LH v1 K=4 + persistent layered front (7+3+30x3) | 1.56e-04 | 4.10e-05 | 43 | 3.36 | 0.460 | 0.399 | 0.492 | 0.574 | 109,076 | 462,343 | 40,607 |
| LH v2 K=4 + persistent layered front (7+3+5x3) | 5.19e-04 | 1.06e-04 | 111 | 3.35 | 0.462 | 0.402 | 0.536 | 0.638 | 108,679 | 460,270 | 107,780 |
| LH v2 K=4 + persistent layered front (7+3+30x3) | 1.64e-04 | 3.81e-05 | 40 | 3.36 | 0.456 | 0.391 | 0.499 | 0.644 | 110,788 | 442,282 | 38,263 |

Published (COMPARISON.md) FER at 3.5 / 3.75 dB: BP(50): 8.46e-04 / 1.68e-04; SGT 5x10: 1.80e-03 / 3.14e-04; SGT 5x40: 6.55e-04 / 8.10e-05

## 5G_BG1_k1056_n1408

Eval Eb/N0 2.75 and 3.0 dB; B=1 latency and throughput at 3.0 dB. Learned models: LH v1: 8513 params, trained 20.0 min (3584 steps); LH v2: 32819 params, trained 25.0 min (1821 steps)

![pareto](pareto_5G_BG1_k1056_n1408.png)

| decoder | FER @2.75 | FER @3.0 | frame errors @3.0 | mean iters @3.0 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 9.92e-03 | 8.91e-04 | 934 | 9.80 | 0.392 | 0.359 | 0.486 | 0.598 | 17,659 | 16,880 | 17,295 |
| Fused BP(200) | 6.38e-03 | 4.06e-04 | 426 | 9.88 | 0.399 | 0.367 | 0.495 | 0.589 | 18,641 | 16,212 | 16,978 |
| Persistent layered BP(25) warps=4 | 9.26e-03 | 8.41e-04 | 882 | 5.24 | 0.765 | 0.726 | 1.066 | 1.357 | 26,326 | 84,663 | 93,320 |
| Persistent layered BP(100) warps=4 | 5.01e-03 | 3.07e-04 | 322 | 5.27 | 0.763 | 0.725 | 1.073 | 1.342 | 26,325 | 54,043 | 80,150 |
| Persistent layered BP(25) warps=8 | 9.26e-03 | 8.41e-04 | 882 | 5.24 | 0.506 | 0.479 | 0.689 | 0.895 | 41,367 | 117,551 | 126,936 |
| Persistent layered BP(100) warps=8 | 5.01e-03 | 3.07e-04 | 322 | 5.27 | 0.500 | 0.475 | 0.684 | 0.853 | 41,366 | 80,027 | 111,021 |
| Persistent layered BP(25) warps=16 | 9.26e-03 | 8.41e-04 | 882 | 5.24 | 0.397 | 0.375 | 0.536 | 0.683 | 50,707 | 125,704 | 132,498 |
| Persistent layered BP(100) warps=16 | 5.01e-03 | 3.07e-04 | 322 | 5.27 | 0.395 | 0.376 | 0.525 | 0.677 | 50,770 | 92,869 | 121,454 |
| LH v1 K=4 + persistent layered front (7+3+5x3) | 6.25e-03 | 4.30e-04 | 451 | 5.23 | 1.165 | 0.829 | 1.278 | 4.518 | 3,965 | 24,556 | 33,267 |
| LH v1 K=4 + persistent layered front (7+3+30x3) | 3.71e-03 | 1.93e-04 | 202 | 5.25 | 1.178 | 0.839 | 1.287 | 4.904 | 3,964 | 14,153 | 22,355 |
| LH v2 K=4 + persistent layered front (7+3+5x3) | 6.56e-03 | 4.86e-04 | 510 | 5.23 | 1.181 | 0.826 | 1.230 | 4.477 | 2,890 | 9,517 | 10,517 |
| LH v2 K=4 + persistent layered front (7+3+30x3) | 3.69e-03 | 1.93e-04 | 202 | 5.25 | 1.201 | 0.838 | 1.250 | 4.517 | 2,876 | 8,421 | 8,103 |

Published (COMPARISON.md) FER at 2.75 / 3.0 dB: BP(50): 1.02e-02 / 1.04e-03; SGT 5x10: 2.24e-02 / 2.26e-03; SGT 5x40: 6.10e-03 / 4.24e-04

## 5G_BG2_k128_n256

Eval Eb/N0 3.0 and 3.5 dB; B=1 latency and throughput at 3.5 dB. Learned models: LH v1: 8401 params, trained 20.0 min (7188 steps); LH v2: 32707 params, trained 25.0 min (5776 steps)

![pareto](pareto_5G_BG2_k128_n256.png)

| decoder | FER @3.0 | FER @3.5 | frame errors @3.5 | mean iters @3.5 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 1.27e-03 | 1.07e-04 | 112 | 4.90 | 0.325 | 0.315 | 0.366 | 0.420 | 81,172 | 94,331 | 92,621 |
| Fused BP(200) | 5.95e-04 | 4.20e-05 | 44 | 4.91 | 0.325 | 0.319 | 0.359 | 0.433 | 82,337 | 93,697 | 90,169 |
| Persistent layered BP(25) warps=4 | 1.10e-03 | 9.73e-05 | 102 | 2.86 | 0.149 | 0.144 | 0.172 | 0.245 | 408,658 | 2,247,378 | 2,959,198 |
| Persistent layered BP(100) warps=4 | 4.35e-04 | 2.77e-05 | 29 | 2.86 | 0.146 | 0.143 | 0.168 | 0.187 | 401,498 | 2,243,081 | 2,902,777 |
| Persistent layered BP(25) warps=8 | 1.10e-03 | 9.73e-05 | 102 | 2.86 | 0.146 | 0.140 | 0.172 | 0.256 | 406,322 | 1,784,595 | 2,171,355 |
| Persistent layered BP(100) warps=8 | 4.35e-04 | 2.77e-05 | 29 | 2.86 | 0.144 | 0.139 | 0.171 | 0.194 | 404,174 | 1,771,983 | 2,157,710 |
| Persistent layered BP(25) warps=16 | 1.10e-03 | 9.73e-05 | 102 | 2.86 | 0.143 | 0.138 | 0.170 | 0.198 | 411,595 | 1,453,838 | 1,620,567 |
| Persistent layered BP(100) warps=16 | 4.35e-04 | 2.77e-05 | 29 | 2.86 | 0.143 | 0.138 | 0.165 | 0.214 | 401,943 | 1,445,224 | 1,485,619 |
| LH v1 K=4 + persistent layered front (7+3+5x3) | 5.26e-04 | 4.10e-05 | 43 | 2.86 | 0.258 | 0.249 | 0.283 | 0.405 | 231,970 | 1,876,437 | 253,773 |
| LH v1 K=4 + persistent layered front (7+3+30x3) | 2.59e-04 | 1.53e-05 | 16 | 2.86 | 0.280 | 0.271 | 0.341 | 0.473 | 241,946 | 1,837,968 | 242,604 |
| LH v2 K=4 + persistent layered front (7+3+5x3) | 6.45e-04 | 5.25e-05 | 55 | 2.86 | 0.269 | 0.258 | 0.315 | 0.445 | 243,890 | 1,826,751 | 225,906 |
| LH v2 K=4 + persistent layered front (7+3+30x3) | 2.71e-04 | 1.53e-05 | 16 | 2.86 | 0.275 | 0.265 | 0.328 | 0.398 | 236,642 | 1,809,817 | 224,954 |

Published (COMPARISON.md) FER at 3.0 / 3.5 dB: BP(50): 1.20e-03 / 1.08e-04; SGT 5x10: 1.51e-03 / 1.30e-04; SGT 5x40: 4.17e-04 / 3.55e-05
