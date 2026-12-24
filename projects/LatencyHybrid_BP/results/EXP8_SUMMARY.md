# Experiment 8 summary (T4, one session, 2026-12-22/23; kernel gouravanirudh/lh-ldpc-exp8-t4)

All decoders on the fused Triton BP (FusedBP / FusedSGT / FusedHybrid; CPU-verified equivalences).
COMPARISON.md Eb/N0 points, 1 M frames at the operating point, same frames for every row. LH: fused BP 15 it,
unsolved frames -> KRunner (5 plain + rounds of 5), K = 4 (best-of-4), select = first converged copy.
Full tables: `exp8_t4/results/exp8/REPORT.md`.

| code | Fused BP(50) | SGT 5x10 + fused | LH cap 50 | Fused BP(200) | SGT 5x40 + fused | LH cap 200 |
|---|---|---|---|---|---|---|
| 704 @3.75 | 1.61e-4 (169) | 3.33e-4 (349) | 9.25e-5 (97) v1=v2 | 8.0e-5 (84) | 1.04e-4 (109) | 5.8e-5 (61) v2 |
| 1408 @3.0 | 8.92e-4 (935) | 2.54e-3 (2664) | 8.83e-4 (926) v1 | 4.1e-4 (428) | 4.45e-4 (467) | 7.1e-4 (741) v1 |
| 256 @3.5 | 1.07e-4 (112) | 1.55e-4 (163) | 7.15e-5 (75) v1 | 4.4e-5 (46) | 3.2e-5 (34) | 4.9e-5 (51) v1 |

B=1 mean / p99 (ms), op point: 704 BP 0.34/0.44, SGT5x10 0.54/3.57, LH50 0.48/0.61; 1408 BP 0.39/0.61,
SGT5x10 1.78/8.48, LH50 0.62/1.83; 256 BP 0.32/0.43, SGT5x10 0.52/0.69, LH50 0.53/0.60.

1. Cap 50: LH beats SGT 5x10 on all codes (3.6x / 2.9x / 2.2x lower FER) with lower p99; vs fused BP(50):
   0.57x (704), 1.0x (1408), 0.67x (256).
2. Cap 200: LH beats SGT 5x40 and BP(200) on 704 only; worse on 1408 and 256 (first-converged-copy rule;
   exp9 tests likelihood selection).
3. Wrapper overhead: FusedHybrid / FusedSGT add 0.14-0.2 ms B=1 mean over plain fused BP (full check-message
   state copy + extra host sync per decode, even when the frame converged) -> lazy state (exp10).
4. v2 OOM on 1408 (no chunking here; exp9 chunks).
