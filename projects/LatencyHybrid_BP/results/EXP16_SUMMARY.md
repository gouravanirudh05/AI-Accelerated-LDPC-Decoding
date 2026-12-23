# Experiment 16 summary (T4, one session, 2026-12-23; kernel gouravanirudh/lh-ldpc-exp16-t4)

No training. Layered SPA everywhere; LH = exp12 layered LH v1 model (cap 100 = 7 + 3 + 30 x 3, K = 4, ml selection).
New: `lh/regkernel.py` -- RegBP, a Triton kernel generated per code with bit indices and check messages held in
registers for the whole decode (per-tile power-of-two shapes, LLR copy inside the kernel), and GraphedBP /
GraphedFront (B = 1 decode replayed through a CUDA graph). Full tables: `exp16_t4/results/exp16/REPORT.md`.

## 1. Where the fixed cost was (median ms per B = 1 call, 0 iterations)
| code | sync only | PersistentBP eager | PersistentBP graph | RegBP eager | RegBP graph |
|---|---|---|---|---|---|
| 704 | 0.007 | 0.084 | 0.031 | 0.091 | 0.040 |
| 1408 | 0.008 | 0.094 | 0.032 | 0.095 | 0.049 |
| 256 | 0.008 | 0.092 | 0.030 | 0.089 | 0.032 |
About 0.05-0.06 ms of every eager decode was Python + Triton launch + small copies; a CUDA graph removes it.

## 2. Per-iteration cost at B = 1 (frames that never converge, us)
| code | PersistentBP w16 | RegBP w8 | RegBP w16 | RegBP w32 | chosen |
|---|---|---|---|---|---|
| 704 | 78.5 | 20.9 | 49.1 | 44.2 | w8 |
| 1408 | 139.4 | 63.0 | 60.6 | 53.3 | w32 |
| 256 | 30.7 | 22.2 | 21.2 | 35.2 | w16 |
The inline syndrome (parity inside the layered pass) stops about one iteration later and is slower on every code: dropped.

## 3. Validation (16384 frames at the lower Eb/N0)
* RegBP vs PersistentBP: 1408 and 256 identical (0 frames with other bits, 0 with other iteration counts); 704: 9 frames
  with other bits (5 vs 9 frame errors) -- the per-tile shapes change the float reduction order inside the SPA; FER at
  1M frames 5.82e-5 (61) vs 5.63e-5 (59), the same within noise.
* Graph replay vs eager (B = 1, 500 frames): 0 different decisions on all codes.
* LH with graphed RegBP front vs exp14 LH: 0 / 2 / 0 different decisions in 2000 B = 1 frames.

## 4. Rows (FER at op point (frame errors), B = 1 mean / p99 ms)
| code | PersistentBP(100) [exp14] | RegBP(100) + graph | LH v1 cap 100 [exp14 lean] | **LH v1 cap 100 + graphed RegBP front** |
|---|---|---|---|---|
| 704 @3.75 | 5.63e-5 (59), 0.169 / 0.267 | 5.82e-5 (61), **0.083** / 0.138 | 3.72e-5 (39), 0.235 / 0.350 | 4.01e-5 (42), **0.128 / 0.188** |
| 1408 @3.0 | 3.07e-4 (322), 0.351 / 0.624 | 3.07e-4 (322), **0.226** / 0.395 | 1.83e-4 (192), 0.506 / 2.120 | 1.80e-4 (189), **0.355 / 1.412** |
| 256 @3.5 | 2.77e-5 (29), 0.104 / 0.208 | 2.77e-5 (29), **0.049** / 0.073 | 1.53e-5 (16), 0.155 / 0.241 | 1.43e-5 (15), **0.084 / 0.118** |

* Plain layered BP: 2.0x / 1.6x / 2.1x lower B = 1 mean than exp14 at the same FER; throughput at B = 1024 up 2.3x on 704.
* LH: 1.8x / 1.4x / 1.8x lower mean, same FER. vs the original BP-SGT 5x10 decoder (exp6: 4.78 / 9.66 / 3.94 ms):
  **37x / 27x / 47x faster**, at FER 2.6x / 2.5x / 2.5x below BP-SGT 5x40 (exp10: 1.04e-4 / 4.54e-4 / 3.6e-5).
* 1408 still carries a tail (mean 0.355 vs median 0.250, p99 1.41 ms): frames unsolved after 7 iterations go through
  the host-driven K-copy tail. Next: make the tail itself faster / rarer.
