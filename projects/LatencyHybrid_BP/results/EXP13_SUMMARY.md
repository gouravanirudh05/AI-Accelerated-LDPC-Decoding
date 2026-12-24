# Experiment 13 summary (T4, one session, 2026-12-23; kernel gouravanirudh/lh-ldpc-exp13-t4)

Layered LH (exp12 models loaded, no retraining) with the fast path: persistent layered front with 16 warps per
codeword + tail iterations as one Triton launch each (lh.persistent.LayeredFusedDecoder: layered SPA pass,
syndrome and round statistics for all copies in one kernel), learned module between rounds inside the CUDA graph.
1 M frames at the operating point (COMPARISON.md points), same frames for every row.
Validation (16384 frames): fast path vs exp12 path -> same frames in error (11/11, 98/98, 12/12), 0 frames with
another iteration count, 0-8 frames with other bits (all frames in error either way).
Full tables: `exp13_t4/results/exp8/REPORT.md`.

FER at op point (frame errors), B=1 mean / p99 ms:
| code | Fused BP(200) | Persistent layered BP(100) w16 | LH-layered cap 25, exp12 path | LH-layered cap 25, fast | LH-layered cap 100, fast |
|---|---|---|---|---|---|
| 704 @3.75 | 7.9e-5 (83), 0.34/0.52 | 5.6e-5 (59), 0.21/0.37 | 1.00e-4 (105), 0.50/0.68 | 9.9e-5 (104), 0.31/0.42 | 3.9e-5 (41), 0.32/0.42 |
| 1408 @3.0 | 4.11e-4 (431), 0.39/0.57 | 3.07e-4 (322), 0.40/0.68 | 4.30e-4 (451), 1.16/4.46 | 4.31e-4 (452), 0.58/1.57 | 1.72e-4 (180), 0.59/1.67 |
| 256 @3.5 | 4.3e-5 (45), 0.33/0.45 | 2.8e-5 (29), 0.15/0.20 | 4.1e-5 (43), 0.26/0.33 | 4.2e-5 (44), 0.25/0.34 | 1.7e-5 (18), 0.27/0.35 |

(LH rows: v1; v2 is equal within noise. SGT reference, exp10 same frames: SGT 5x40 + fused BP 1.04e-4 / 4.54e-4 /
3.6e-5; SGT 5x40 original decoder (exp6) 4.76 / 7.25 / 3.94 ms mean.)

1. Fast path = exp12 path in decisions; latency 1.6x (704), 2.0x mean / 2.8x p99 (1408) lower; 256 unchanged
   (its tail was already small).
2. LH-layered cap 100 is the best decoder so far on every code: FER 2.7x / 2.6x / 2.1x below SGT 5x40 at
   0.32 / 0.59 / 0.27 ms mean (12-15x faster than the original SGT 5x40 decoder).
3. Remaining overhead vs plain persistent layered BP (+0.11 ms on 704/256, +0.19 ms mean on 1408): per-call buffer
   allocation (C memset), one host sync to find unsolved frames, and the tail itself on 1408 (more unsolved frames).
