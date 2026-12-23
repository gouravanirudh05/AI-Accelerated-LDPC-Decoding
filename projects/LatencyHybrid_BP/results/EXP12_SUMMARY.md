# Experiment 12 summary (T4, one session, 2026-12-23; kernel gouravanirudh/lh-ldpc-exp12-t4)

(a) Persistent layered BP num_warps sweep; (b) LH retrained on row-layered SPA (T0 = 10, Tr = 3, K = 4,
likelihood selection, 4 perturbation rounds) with a persistent layered front (7 iterations, num_warps = 4) and a
layered PyTorch tail (lh.parallel.KRunner). Caps 25 / 100 layered iterations. 1 M frames at the op point.
Full tables: `exp12_t4/results/exp8/REPORT.md`.

Persistent layered BP, B=1 mean ms (FER of BP(100) layered):
| code | warps 4 | warps 8 | warps 16 | Fused flood BP(200) |
|---|---|---|---|---|
| 704 @3.75 | 0.296 | 0.232 | 0.209 (5.6e-5) | 0.341 (7.6e-5) |
| 1408 @3.0 | 0.763 | 0.500 | 0.395 (3.07e-4) | 0.399 (4.06e-4) |
| 256 @3.5 | 0.146 | 0.144 | 0.143 (2.8e-5) | 0.325 (4.2e-5) |

LH-layered (FER at op point, frame errors, B=1 mean / p99 ms):
| code | layered BP(25) / BP(100) | LH-layered cap 25 | LH-layered cap 100 |
|---|---|---|---|
| 704 | 1.57e-4 / 5.63e-5 | 1.00e-4 (105), 0.46/0.62 (v1) | 3.81e-5 (40), 0.46/0.64 (v2) |
| 1408 | 8.41e-4 / 3.07e-4 | 4.30e-4 (451), 1.17/4.52 (v1) | 1.93e-4 (202), 1.18/4.90 (v1=v2) |
| 256 | 9.73e-5 / 2.77e-5 | 4.10e-5 (43), 0.26/0.41 (v1) | 1.53e-5 (16), 0.28/0.47 (v1=v2) |

1. num_warps = 16 makes persistent layered BP the fastest plain-BP decoder on every code (1408 ties fused), with
   lower FER than fused flooding at 2x the iteration count.
2. LH-layered gives the best FER so far (1408 cap 100: 1.93e-4 = 2.35x below SGT 5x40 4.54e-4 from exp10), but
   its latency is not yet competitive: the front ran with 4 warps and the unsolved frames (more after 7 layered
   iterations) run the layered PyTorch tail. Next: 16-warp front + tail on the fused / persistent kernels.
