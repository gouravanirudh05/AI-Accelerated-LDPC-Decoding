# Experiment 10 summary (T4, one session, 2026-12-23; kernel gourasri/lh-ldpc-exp10-t4)

Exp9 models loaded (no retraining), wrapper overhead fix (lazy fused state: no state copy / extra sync when every
frame converges in the fused part). Same setup as exp9: all decoders on fused Triton BP, COMPARISON.md points,
1 M frames at the operating point, likelihood selection, K = 4. FER reproduces exp9 exactly.
Full tables: `exp10_t4/results/exp8/REPORT.md`.

FER at op point (frame errors), B=1 mean / p99 ms:
| code | Fused BP(200) | SGT 5x40 + fused | LH v1 cap 200 | SGT 5x10 + fused | LH cap 50 (v2 / v1 on 1408) |
|---|---|---|---|---|---|
| 704 @3.75 | 7.7e-5 (81), 0.35/0.47 | 1.04e-4 (109), 0.50/0.79 | 3.9e-5 (41), 0.36/0.52 | 3.33e-4 (349), 0.54/3.91 | 6.7e-5 (70), 0.35/0.46 |
| 1408 @3.0 | 4.13e-4 (433), 0.41/0.65 | 4.54e-4 (476), 0.53/0.74 | 2.39e-4 (251), 0.55/1.81 | 2.54e-3 (2662), 1.85/9.91 | 4.55e-4 (477), 0.53/1.72 |
| 256 @3.5 | 4.5e-5 (47), 0.35/0.46 | 3.6e-5 (38), 0.49/0.68 | 1.9e-5 (20), 0.35/0.46 | 1.54e-4 (162), 0.50/0.60 | 3.2e-5 (34), 0.34/0.45 |

1. Overhead fixed: LH median/p95 = fused BP (704 median 0.34 vs 0.32 ms; 256 0.33 vs 0.32 ms).
2. LH cap 200: 1.9-2.7x lower FER than SGT 5x40 at equal or lower latency (704, 256) / similar mean (1408).
3. 1408: mean 0.53-0.55 ms and p99 ~1.8 ms vs median 0.36-0.38 ms: the few % of frames that reach the learned
   rounds run them on the PyTorch engine (lh.parallel.KRunner).
4. vs the original BP-SGT decoder (exp6: 4.78 / 9.66 / 3.94 ms mean): LH is 13-18x faster at 2-5x lower FER.
