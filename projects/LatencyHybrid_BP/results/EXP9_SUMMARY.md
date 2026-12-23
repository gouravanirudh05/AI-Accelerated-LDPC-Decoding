# Experiment 9 summary (T4, one session, 2026-12-23; kernel gourasri/lh-ldpc-exp9-t4; exp8_final.py
# --select ml --pert-rounds 4 --chunk 512; outputs under exp9_t4/results/exp8/)

Exp8 setup (all decoders on fused Triton BP, COMPARISON.md points, 1 M frames at the op point, same frames)
with three changes in the LH tail (KRunner select="ml"): during the 4 perturbation rounds a frame stops early only
when its plain copy 0 converges; at the end of the perturbation phase and later any converged copy stops it;
offsets removed after the perturbation phase; output = converged copy with the largest sum(llr * sign(L)).
v2 module run in chunks of 512 rows (no OOM). K = 4, trained best-of-4 (v1 20 min, v2 25 min).

| code (op) | Fused BP(50) | SGT 5x10 + fused | LH cap 50 (best of v1/v2) | Fused BP(200) | SGT 5x40 + fused | LH cap 200 |
|---|---|---|---|---|---|---|
| 704 @3.75 | 1.59e-4 (167) | 3.33e-4 (349) | 6.7e-5 (70) v2 | 7.5e-5 (79) | 1.04e-4 (109) | 3.9e-5 (41) v1=v2 |
| 1408 @3.0 | 8.93e-4 (936) | 2.54e-3 (2661) | 4.54e-4 (476) v1 | 4.10e-4 (430) | 4.52e-4 (474) | 2.41e-4 (253) v1 |
| 256 @3.5 | 1.07e-4 (112) | 1.55e-4 (163) | 3.3e-5 (35) v2 | 4.2e-5 (44) | 3.3e-5 (35) | 2.0e-5 (21) v2 |

Lower Eb/N0 point, LH cap 50 vs fused BP(50) vs SGT 5x10: 704 3.85e-4 / 8.58e-4 / 1.66e-3; 1408 6.29e-3 /
9.92e-3 / 2.19e-2; 256 4.43e-4 / 1.27e-3 / 1.53e-3.

1. Likelihood selection fixed the cap-200 problem: LH now beats SGT 5x40 and BP(200) on all three codes
   (0.38x / 0.53x / 0.60x vs SGT 5x40 at cap 200).
2. At cap 50, LH has 4.6-5.6x lower FER than SGT 5x10 and 0.31-0.51x of fused BP(50); it matches or beats
   SGT 5x40 (200 iterations) with 50 iterations (704 better; 1408 and 256 tie).
3. v1 (8.5k params) ~= v2 (32.8k) except 256 / 704 at cap 50 where v2 is slightly better (within noise).
4. Latency (pre-overhead-fix wrapper): LH B=1 mean 0.47-0.74 ms vs fused BP 0.32-0.41, SGT 5x10 0.53-1.81;
   p99 LH 0.58-2.5 ms vs SGT 5x10 0.83-8.7 ms. Exp10 measures the lazy-state fix with these models.
