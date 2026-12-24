# Experiment 2 summary (T4, one session, 2026-12-21/22; kernel gouravanirudh/lh-ldpc-exp2-t4)

Full tables: `exp2_t4/results/exp2/REPORT.md`. Base: flooding SPA. Schedule 20 plain + 4 rounds x 5
iterations (cap 40), messages kept; OffsetNet (8.4k params, protograph pooling) trained 15 min per code
on BP(20) failures. FER at the operating point (frame errors in brackets):

| code | BP(40) | PT pooled 20+4x5 | PT local | PT restart | hand PriorTilt | BP(50) | PT pooled 20+6x5 |
|---|---|---|---|---|---|---|---|
| 5G 704 @3.75 | 1.56e-4 (32) | 1.12e-4 (23) | 1.17e-4 (24) | 1.95e-4 (40) | 4.98e-4 (102) | 1.07e-4 (22) | 7.8e-5 (16) |
| 5G 1408 @3.25 | 4.9e-5 (10) | 5.4e-5 (11) | 5.4e-5 (11) | 1.12e-4 (23) | 4.54e-4 (93) | 4.4e-5 (9) | 4.4e-5 (9) |
| 5G 256 @3.5 | 1.37e-4 (28) | 1.22e-4 (25) | 1.22e-4 (25) | 1.46e-4 (30) | 3.71e-4 (76) | 1.12e-4 (23) | 9.3e-5 (19) |

At the lower Eb/N0 point (more errors, tighter estimate): 704 PT 1.10e-3 vs BP(40) 1.15e-3; 1408 1.15e-3
vs 1.10e-3; 256 1.42e-3 vs 1.39e-3.

1. The learned module ~ matches continuing BP for the same iterations; no gain beyond Monte Carlo noise.
2. Keeping messages matters: the restart variant (how BP-GNN/SGT/PGNN/DAT work) is ~2x worse.
3. Protograph pooling adds nothing over the local module here.
4. Hand PriorTilt (random-sign offsets) hurts: 3-10x worse than BP(40) - it disturbs slow-converging frames.
5. B=1 mean latency +0.22-0.25 ms over BP: per-iteration round statistics were tracked from iteration 0.
   Fixed after exp2 (stats only from T0 - Tr), applies to exp3 on.

Interpretation: on 5G codes at FER ~1e-4 the frames BP has not solved by iteration 20 are mostly slow
frames that more BP iterations fix; the rare hard failures after 50 iterations are not fixed by a cheap
module. The latency win so far is the engine (exp1: 3.5x at equal FER), not the module.
