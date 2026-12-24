# Experiment 11 summary (T4, one session, 2026-12-23; kernel gouravanirudh/lh-ldpc-exp11-t4)

Persistent Triton BP (lh/persistent.py): one kernel launch per decode, one program per codeword, device-side
early stop (no host sync), flooding (2 passes / iteration) or row-layered (tile = base row). Validation on 16384
frames per code: persistent flood == Runner flood (same frames in error 16/16, 9/9, 24/24), persistent layered ==
Runner layered (18/16, 11/11, 18/18). Full tables: `exp11_t4/results/exp11/REPORT.md`.

FER at op point (frame errors), B=1 mean ms, throughput at B=4096 (cw/s):
| code | BP(50) original | Fused SPA(50) (exp7) | Persistent flood(50) | Persistent layered(25) | Persistent layered(50) |
|---|---|---|---|---|---|
| 704 @3.75 | 1.53e-4 (160), 4.30, 41.5k | 1.61e-4, 0.332, 46.3k | 1.59e-4, 0.526, 129k | 1.57e-4, 0.305, 345k | 8.5e-5 (89), 0.306, 327k |
| 1408 @3.25 | 5.6e-5 (59), 5.67, 16.6k | 5.6e-5, 0.366, 18.8k | 5.6e-5, 1.42, 33.6k | 5.9e-5, 0.667, 103k | 2.6e-5 (27), 0.663, 103k |
| 256 @3.5 | 1.06e-4 (111), 3.42, 78.9k | 1.07e-4, 0.329, 84.8k | 1.07e-4, 0.184, 997k | 9.7e-5, 0.148, 2.95M | 5.05e-5 (53), 0.146, 2.77M |

1. Row-layered at cap 50 has ~half the FER of flooding BP(50) on every code; layered(25) = flooding(50) in FER.
2. B=1 latency: persistent layered is the fastest decoder so far on 704 (0.31 ms) and 256 (0.15 ms); on 1408 it
   is slower than fused flooding (0.66 vs 0.37 ms) because one codeword = one program on one SM (125 us per
   layered iteration with 4 warps) -> exp12 sweeps num_warps 4/8/16.
3. Throughput: 7x (704), 5.5x (1408), 35x (256) the fused engine, since all SMs work on separate codewords.
4. Persistent flooding: same FER as BP(50); faster than fused only on 256 (fewer, smaller tiles).
