# Experiment 4 summary (T4, one session, 2026-12-22; kernel gouravanirudh/lh-ldpc-exp4-t4)

Full tables: `exp4_t4/results/exp4/REPORT.md`. Deep Monte Carlo: 1,048,576 frames at the operating point,
204,800 below it, 1000 B=1 frames. Learned K-parallel (best-of-K, K = 4), base flooding SPA, cap 40.

| code (op point) | BP(40) | BP(50) | learned 20+4x5 K=2 (= K=4) | learned 10+6x5 | lower Eb/N0: BP(40) / BP(50) / learned |
|---|---|---|---|---|---|
| 5G 704 @3.75 | 1.98e-4 (208) | 1.52e-4 (159) | 1.32e-4 (138) | 3.35e-4 (351) | 1.02e-3 / 8.30e-4 / 7.71e-4 |
| 5G 256 @3.5 | 1.37e-4 (144) | 1.07e-4 (112) | 8.3e-5 (87) | 2.39e-4 (251) | 1.59e-3 / 1.30e-3 / 1.28e-3 |
| 5G 1408 @3.25 | 7.8e-5 (82) | 5.6e-5 (59) | 7.3e-5 (77) | OOM | 1.10e-3 / 7.67e-4 / 1.08e-3 |

1. Confirmed on 704 and 256: 0.67x / 0.61x FER vs BP(40) at the same cap (well outside noise), 0.87x / 0.78x
   vs BP(50); ~0.8x at the lower point. 1408: no gain (0.94x, noise).
2. K = 2 = K = 4 (identical errors): one learned perturbation copy + the plain copy is enough.
3. First module call at T0 = 10 is ~2x WORSE than BP(40): it perturbs slow-but-converging frames. Long first
   run essential. (T0 = 10 OOM on 1408: 23 % of a 4096 batch unsolved at iteration 10, x K copies.)
4. B=1 mean still +0.2 ms over BP (704 1.51 vs 1.30 ms): eager per-call init of hook state (~10 launches
   outside the CUDA graph) + one extra host sync. Fixed for exp5 (reset inside the graph at T0 - Tr).
