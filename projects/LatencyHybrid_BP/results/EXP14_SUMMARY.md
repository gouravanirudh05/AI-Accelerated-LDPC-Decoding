# Experiment 14 summary (T4, one session, 2026-12-23; kernel gouravanirudh/lh-ldpc-exp14-t4)

Lean layered LH (exp12 models): persistent front buffers reused per batch size, kernel-side zero-init of the check
messages (no memset), one 1-byte device->host read (conv.all()) to decide whether any frame needs the tail.
Validation (16384 frames): lean path vs exp12 path -> same frames in error (11/11, 98/98, 12/12), 0 frames with
another iteration count. Full tables: `exp14_t4/results/exp8/REPORT.md`.

FER at op point (frame errors), B=1 mean / p99 ms, same session:
| code | Persistent layered BP(100) w16 / reused | LH-layered cap 100, exp13 path | LH-layered cap 100, lean | LH-layered cap 25, lean |
|---|---|---|---|---|
| 704 @3.75 | 5.6e-5 (59), 0.193/0.300 / 0.169/0.264 | 3.9e-5 (41), 0.307/0.389 | 3.9e-5 (41), 0.228/0.324 | 9.9e-5 (104), 0.224/0.329 |
| 1408 @3.0 | 3.07e-4 (322), 0.396/0.670 / 0.354/0.632 | 1.81e-4 (190), 0.576/1.614 | 1.79e-4 (188), 0.504/1.683 | 4.31e-4 (452), 0.498/1.782 |
| 256 @3.5 | 2.8e-5 (29), 0.131/0.177 / 0.106/0.168 | 1.6e-5 (17), 0.302/0.586 | 1.6e-5 (17), 0.162/0.206 | 4.2e-5 (44), 0.152/0.194 |

1. Lean path: -0.08 ms (704), -0.07 ms (1408), -0.14 ms (256) mean at identical decisions; LH is now within
   ~0.06 ms of plain persistent BP on 704 / 256.
2. Reused buffers alone: plain persistent BP -0.02 to -0.04 ms (0.169 / 0.354 / 0.106 ms).
3. vs the original BP-SGT 5x10 decoder (exp6: 4.78 / 9.66 / 3.94 ms mean): LH cap 100 lean is 21x / 19x / 24x faster,
   at FER 2.7x / 2.5x / 2.2x below BP-SGT 5x40 (exp10: 1.04e-4 / 4.54e-4 / 3.6e-5).
4. 1408 mean / p99 still carry the tail (more frames unsolved after 7 layered iterations) -> exp15 (neural BP) aims to
   reduce the number of tail frames for every code.
