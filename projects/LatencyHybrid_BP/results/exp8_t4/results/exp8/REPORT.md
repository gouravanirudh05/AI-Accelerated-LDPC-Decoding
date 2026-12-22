# Experiment 8: ours vs trained BP-SGT, all on the fused Triton BP, one T4 session, same frames



SGT rows use the final BP-SGT checkpoints (k = 0.5 n, restart every 10 or 40 iterations). Ours: fused SPA for 15 iterations, unsolved frames continue: 5 plain iterations + rounds of 5 with messages kept, K = 4 copies (copy 0 plain BP). All BP is the fused Triton kernel. Equal total BP iterations: cap 50 vs SGT 5x10 / BP(50), cap 200 vs SGT 5x40 / BP(200).



## 5G_BG1_k528_n704

Eval Eb/N0 3.5 and 3.75 dB; B=1 latency and throughput at 3.75 dB. Learned models: LH v1: 8513 params, trained 20.0 min (2801 steps); LH v2: 32819 params, trained 25.0 min (1738 steps)

![pareto](pareto_5G_BG1_k528_n704.png)

| decoder | FER @3.5 | FER @3.75 | frame errors @3.75 | mean iters @3.75 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 8.62e-04 | 1.61e-04 | 169 | 6.28 | 0.336 | 0.325 | 0.383 | 0.441 | 44,559 | 49,408 | 49,661 |
| Fused BP(200) | 4.84e-04 | 8.01e-05 | 84 | 6.29 | 0.341 | 0.330 | 0.387 | 0.570 | 44,982 | 49,659 | 50,541 |
| SGT 5x10 + fused BP | 1.65e-03 | 3.33e-04 | 349 | 6.33 | 0.538 | 0.490 | 0.565 | 3.568 | 14,844 | 35,838 | 34,636 |
| SGT 5x40 + fused BP | 4.84e-04 | 1.04e-04 | 109 | 6.29 | 0.604 | 0.595 | 0.680 | 0.770 | 37,337 | 49,561 | 49,618 |
| LH v1 K=4 + fused BP (20+6x5) | 7.02e-04 | 9.25e-05 | 97 | 6.27 | 0.594 | 0.464 | 0.533 | 0.634 | 41,578 | 49,365 | 46,829 |
| LH v1 K=4 + fused BP (20+36x5) | 5.53e-04 | 7.25e-05 | 76 | 6.28 | 0.477 | 0.466 | 0.523 | 0.612 | 42,644 | 50,403 | 46,674 |
| LH v2 K=4 + fused BP (20+6x5) | 6.14e-04 | 9.25e-05 | 97 | 6.27 | 0.477 | 0.464 | 0.519 | 0.608 | 42,452 | 50,222 | 42,650 |
| LH v2 K=4 + fused BP (20+36x5) | 4.39e-04 | 5.82e-05 | 61 | 6.28 | 0.491 | 0.476 | 0.540 | 0.590 | 41,947 | 49,344 | 42,559 |

Published (COMPARISON.md) FER at 3.5 / 3.75 dB: BP(50): 8.46e-04 / 1.68e-04; SGT 5x10: 1.80e-03 / 3.14e-04; SGT 5x40: 6.55e-04 / 8.10e-05

## 5G_BG1_k1056_n1408

Eval Eb/N0 2.75 and 3.0 dB; B=1 latency and throughput at 3.0 dB. Learned models: LH v1: 8513 params, trained 20.0 min (2484 steps); LH v2: 32819 params, trained 25.0 min (1609 steps)

![pareto](pareto_5G_BG1_k1056_n1408.png)

| decoder | FER @2.75 | FER @3.0 | frame errors @3.0 | mean iters @3.0 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 9.92e-03 | 8.92e-04 | 935 | 9.80 | 0.393 | 0.360 | 0.492 | 0.612 | 18,793 | 16,557 | 16,850 |
| Fused BP(200) | 6.29e-03 | 4.08e-04 | 428 | 9.88 | 0.393 | 0.362 | 0.493 | 0.590 | 18,601 | 15,816 | 16,526 |
| SGT 5x10 + fused BP | 2.19e-02 | 2.54e-03 | 2664 | 11.46 | 1.776 | 0.529 | 4.614 | 8.477 | 1,084 | 1,070 | 1,144 |
| SGT 5x40 + fused BP | 6.26e-03 | 4.45e-04 | 467 | 9.88 | 0.678 | 0.649 | 0.808 | 0.931 | 15,959 | 11,312 | 13,159 |
| LH v1 K=4 + fused BP (20+6x5) | 9.86e-03 | 8.83e-04 | 926 | 9.79 | 0.615 | 0.498 | 0.607 | 1.828 | 7,120 | 5,616 | 8,521 |
| LH v1 K=4 + fused BP (20+36x5) | 8.14e-03 | 7.07e-04 | 741 | 9.83 | 0.626 | 0.507 | 0.631 | 1.786 | 6,945 | 5,622 | 2,458 |
| LH v2 K=4 + fused BP (20+6x5) | - | - | - | - | - | - | - | - | nan | nan | nan |
| LH v2 K=4 + fused BP (20+36x5) | - | - | - | - | - | - | - | - | nan | nan | nan |

Published (COMPARISON.md) FER at 2.75 / 3.0 dB: BP(50): 1.02e-02 / 1.04e-03; SGT 5x10: 2.24e-02 / 2.26e-03; SGT 5x40: 6.10e-03 / 4.24e-04

## 5G_BG2_k128_n256

Eval Eb/N0 3.0 and 3.5 dB; B=1 latency and throughput at 3.5 dB. Learned models: LH v1: 8401 params, trained 20.0 min (9461 steps); LH v2: 32707 params, trained 25.0 min (5762 steps)

![pareto](pareto_5G_BG2_k128_n256.png)

| decoder | FER @3.0 | FER @3.5 | frame errors @3.5 | mean iters @3.5 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fused BP(50) | 1.27e-03 | 1.07e-04 | 112 | 4.90 | 0.320 | 0.312 | 0.352 | 0.429 | 81,116 | 92,673 | 91,237 |
| Fused BP(200) | 6.29e-04 | 4.39e-05 | 46 | 4.91 | 0.324 | 0.315 | 0.357 | 0.435 | 82,139 | 93,054 | 88,765 |
| SGT 5x10 + fused BP | 1.54e-03 | 1.55e-04 | 163 | 4.91 | 0.517 | 0.501 | 0.564 | 0.691 | 75,247 | 76,020 | 74,206 |
| SGT 5x40 + fused BP | 4.84e-04 | 3.24e-05 | 34 | 4.90 | 0.599 | 0.592 | 0.679 | 0.796 | 59,894 | 89,674 | 83,526 |
| LH v1 K=4 + fused BP (20+6x5) | 1.30e-03 | 7.15e-05 | 75 | 4.90 | 0.532 | 0.462 | 0.534 | 0.599 | 68,832 | 92,483 | 76,062 |
| LH v1 K=4 + fused BP (20+36x5) | 1.17e-03 | 4.86e-05 | 51 | 4.90 | 0.481 | 0.469 | 0.542 | 0.709 | 66,560 | 91,737 | 73,552 |
| LH v2 K=4 + fused BP (20+6x5) | 1.30e-03 | 7.25e-05 | 76 | 4.90 | 0.472 | 0.457 | 0.540 | 0.587 | 69,426 | 92,042 | 75,255 |
| LH v2 K=4 + fused BP (20+36x5) | 1.21e-03 | 5.44e-05 | 57 | 4.90 | 0.479 | 0.468 | 0.533 | 0.749 | 68,317 | 92,608 | 75,703 |

Published (COMPARISON.md) FER at 3.0 / 3.5 dB: BP(50): 1.20e-03 / 1.08e-04; SGT 5x10: 1.51e-03 / 1.30e-04; SGT 5x40: 4.17e-04 / 3.55e-05
