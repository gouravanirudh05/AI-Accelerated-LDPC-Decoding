# Experiment 6 summary (T4, one session, 2026-12-22; kernel gourasri/lh-ldpc-exp6-t4)

Head-to-head vs the trained BP-SGT checkpoints at the COMPARISON.md Eb/N0 points; same frames for every row;
512k frames at the operating point. SGT rows reproduce the published numbers within noise (704: 5x10 2.96e-4 vs
3.14e-4 published, 5x40 8.6e-5 vs 8.1e-5; 1408: 5x10 2.69e-3 vs 2.26e-3, 5x40 4.43e-4 vs 4.24e-4; 256 within
noise). "SGT fast" = the same SGT refine inside the lh engine (CPU-verified identical to SGT.decode).
Ours (LH): 20 SPA + rounds of 5, messages kept, K = 2 (trained best-of-2); v1 8.5k params (15 min), v2 32.8k
params (message features + edge-gated attention + gated aggregation, 25 min). Full tables:
`exp6_t4/results/exp6/REPORT.md`.

Equal budget 50 iterations (FER at op point, frame errors):
| code | BP(50) | SGT 5x10 | LH v1 | LH v2 | B=1 mean/p99: SGT orig / SGT fast / LH |
|---|---|---|---|---|---|
| 704 @3.75 | 1.49e-4 (78) | 2.96e-4 (155) | 1.03e-4 (54) | 8.4e-5 (44) | 4.78/14.5, 1.31/3.74, 1.30/2.03 ms |
| 1408 @3.0 | 8.5e-4 (448) | 2.69e-3 (1412) | 9.4e-4 (492) | OOM | 9.66/28.5, 2.92/10.2, 1.79/2.94 ms |
| 256 @3.5 | 1.13e-4 (59) | 1.35e-4 (71) | 8.8e-5 (46) | 9.0e-5 (47) | 3.94/6.55, 0.98/1.46, 0.99/1.47 ms |

Equal budget 200 iterations:
| code | BP(200) | SGT 5x40 | LH v1 | LH v2 |
|---|---|---|---|---|
| 704 | 7.8e-5 (41) | 8.6e-5 (45) | 5.9e-5 (31) | 5.5e-5 (29) |
| 1408 | 4.2e-4 (219) | 4.4e-4 (232) | 7.1e-4 (373) | OOM |
| 256 | 4.4e-5 (23) | 3.2e-5 (17) | 6.5e-5 (34) | 7.3e-5 (38) |

1. vs SGT 5x10 (main SGT config): LH has 3.5x (704) / 2.9x (1408) / 1.5x (256) lower FER at equal or lower
   latency, much lower p99 on long codes. On 1408 LH is still ~10 % worse than plain BP(50).
2. vs SGT 5x40 at cap 200: LH better on 704, worse on 1408 and 256 - and worse than plain BP(200) there.
   Cause (hypothesis): first-converged-copy-wins; over 36 perturbation rounds a perturbed copy can converge to
   a wrong valid codeword before plain copy 0 converges to the right one (undetected errors).
   Fixes: likelihood-based selection among converged copies; perturb only in the trained rounds; v2 chunking.
3. v2 OOM on 1408 at B=4096 FER batches (v2 tensors [rows, m, dc, d]).
