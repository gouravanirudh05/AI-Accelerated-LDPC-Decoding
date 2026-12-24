# Experiment 15 summary (T4, one session, 2026-12-23; kernel gourasri/lh-ldpc-exp15-t4) -- negative result

Architecture change for every frame: neural layered SPA ("nspa", lh/mp.py): every check-to-bit message multiplied by a
learned weight per (iteration, 5G base-graph edge type) -- 1230 weights (BG1) / 590 (BG2), trained 15 min with the
multi-iteration BCE over 10 unrolled layered iterations (iterations >= 10 reuse the last row), run inside the
persistent kernel; the layered LH v1 retrained on top of it (20 min). Same-session baselines: original BP(50)
(common.bp) and the original BP-SGT 5x10 decoder (131072 frames), SGT 5x10 / 5x40 on fused BP.
Full tables: `exp15_t4/results/exp8/REPORT.md`.

## Plain vs neural layered SPA, same persistent kernel (FER at op point (frame errors), mean iterations, B = 1 mean)
| code | SPA(25) | neural SPA(25) | SPA(100) | neural SPA(100) |
|---|---|---|---|---|
| 704 @3.75 | 1.57e-4 (165), 3.35 it, 0.175 ms | 9.6e-5 (101), 3.43 it, 0.215 ms | 5.6e-5 (59), 3.36 it, 0.182 ms | 8.0e-5 (84), 3.43 it, 0.214 ms |
| 1408 @3.0 | 8.4e-4 (882), 5.24 it, 0.356 ms | 9.2e-4 (959), 5.53 it, 0.404 ms | 3.1e-4 (322), 5.27 it, 0.355 ms | 7.4e-4 (778), 5.59 it, 0.400 ms |
| 256 @3.5 | 9.7e-5 (102), 2.86 it, 0.103 ms | 1.1e-4 (115), 2.92 it, 0.107 ms | 2.8e-5 (29), 2.86 it, 0.109 ms | 1.0e-4 (108), 2.93 it, 0.106 ms |

* The neural BP needs MORE iterations on average (+0.06 to +0.3) and is worse at cap 100 on every code (1.4x / 2.4x /
  3.7x higher FER): weights trained for 10 iterations do not extrapolate (iterations 10-99 reuse row 9), and some
  learned weights are negative (min -0.25 / -0.48 on BG1), which destabilises long runs. Only 704 at cap 25 improves.
* Also slower per decode (weight gather per tile; 0.03-0.05 ms).
* LH v1 retrained on the neural BP is worse than LH on plain SPA (704 cap 100: 5.2e-5 vs 3.7e-5 in exp14; 1408:
  4.2e-4 vs 1.8e-4) and slower.
* Decision: drop neural SPA from the main decoder. A Kwak-style boosted second stage (lh/train.py
  train_boost_stage2) would address the iteration extrapolation, but the measured direction (more iterations, not
  fewer) gives no latency case for it.

## Same-session baselines (useful for the headline ratios)
| code | original BP(50), B = 1 mean / p99 | original BP-SGT 5x10, B = 1 mean / p99 | SGT 5x40 + fused BP FER |
|---|---|---|---|
| 704 | 4.39 / 7.84 ms | 4.91 / 15.0 ms | 9.9e-5 (104) |
| 1408 | 6.62 / 12.9 ms | 9.63 / 28.6 ms | 4.5e-4 (476) |
| 256 | 3.43 / 5.97 ms | 3.91 / 6.50 ms | 3.0e-5 (31) |
These reproduce exp6 (4.78 / 9.66 / 3.94 ms for SGT 5x10) within run-to-run variation.
