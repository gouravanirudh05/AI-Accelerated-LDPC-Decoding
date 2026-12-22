# Experiment 5 summary (T4, 2026-12-22; kernel gouravanirudh/lh-ldpc-exp5-t4; script exp4_confirm.py)

Learned K = 2 trained directly with K = 2 (best-of-2), 20 + 4x5 and the same weights with 6 rounds; hook-state
init moved inside the CUDA graph. 1 M frames at the operating point.

| code (op) | BP(40) | learned 20+4x5 | BP(50) | learned 20+6x5 | B=1 mean BP(40) / learned |
|---|---|---|---|---|---|
| 5G 704 @3.75 | 1.97e-4 (207) | 1.65e-4 (173) | 1.52e-4 (159) | 1.27e-4 (133) | 1.27 / 1.29 ms |
| 5G 1408 @3.25 | 7.8e-5 (82) | 8.8e-5 (92) | 5.6e-5 (59) | 6.6e-5 (69) | 1.56 / 1.57 ms |
| 5G 256 @3.5 | 1.37e-4 (144) | 1.13e-4 (119) | 1.06e-4 (111) | 9.4e-5 (99) | 0.98 / 1.00 ms |

1. Latency overhead gone: B=1 mean / p95 / p99 of the hybrid = BP within ~0.02 ms.
2. FER gain smaller than exp4: ~0.84x on 704 and 256 at equal cap, slightly worse on 1408 and at 256's lower
   point. Exp4's model (trained with K = 4, run with K = 2) gave 0.67x / 0.61x: training with more copies
   (more exploration in best-of-K) and/or run-to-run training variance. The module's FER gain is modest and
   code-dependent; latency, not the module, is the robust win.
