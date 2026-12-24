# Experiment 3 summary (T4, one session, 2026-12-22; kernel gouravanirudh/lh-ldpc-exp3-t4)

Full tables: `exp3_t4/results/exp3/REPORT.md`. Base flooding SPA, schedule 20 + 4x5 (cap 40), messages kept.
Unsolved frames at T0 are expanded into K copies; copy 0 = plain BP; first converged copy wins.
Learned: copy-conditioned OffsetNet (8.6k params), best-of-K training (K = 8), 15 min per code.

| code (op point) | BP(40) | BP(50) | hand K=4/8/16 | learned(K8) at K=4/8/16 | lower Eb/N0: BP(40) vs learned |
|---|---|---|---|---|---|
| 5G 704 @3.75 | 1.56e-4 (32) | 1.07e-4 (22) | 1.56e-4 (32) | 8.3e-5 (17) | 1.15e-3 vs 8.8e-4 |
| 5G 256 @3.5 | 1.37e-4 (28) | 1.12e-4 (23) | 1.37e-4 (28) | 7.8e-5 (16) | 1.39e-3 vs 1.05e-3 |
| 5G 1408 @3.25 | 4.9e-5 (10) | 4.4e-5 (9) | 4.9e-5 (10) | 3.9e-5 (8) | 1.10e-3 vs 1.15e-3 |

1. Learned diversity: ~0.55x FER vs BP(40) at the operating point on 704 and 256 (below BP(50) too), ~0.76x at
   the lower point; no gain on 1408. Better than exp2's single-copy module (copy 0 = plain BP lets the other
   copies take bolder offsets without hurting frames BP solves).
2. Hand random-sign copies: exactly BP(40)'s errors (the plain copy always wins) - random diversity is useless.
3. K = 4, 8, 16 identical: training concentrates the useful offset in one copy (best-copy histogram: copy 3 on
   704, copy 1 on 1408) -> K = 2-4 suffices.
4. B=1 mean +0.3 ms over BP: the group-any stop logic ran from iteration 0; fixed for exp4 (only after T0).
Statistics: 16-32 errors per point -> exp4 repeats with 1 M frames.
