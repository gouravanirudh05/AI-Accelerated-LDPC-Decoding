# Experiment 17 summary (T4, one session, 2026-12-23; kernel gouravanirudh/lh-ldpc-exp17-t4)

No training. Layered LH v1 (exp12 model) with the graphed RegBP front (exp16); only the number of plain BP iterations
done inside the one-launch front before unsolved frames go to the host-driven K = 4 tail changes (7 / 12 / 17 / 27),
total cap kept at ~100 layered iterations (rounds R reduced accordingly). Full table: `exp17_t4/results/exp16/REPORT.md`.

FER at op point (frame errors), B = 1 mean / median / p99 ms:
| code | RegBP(100) + graph (plain BP) | front 7 (exp16) | **front 12** | front 17 | front 27 |
|---|---|---|---|---|---|
| 704 @3.75 | 5.8e-5 (61), 0.083 / 0.078 / 0.133 | 4.0e-5 (42), 0.131 / 0.115 / 0.184 | 4.4e-5 (46), 0.124 / 0.118 / 0.206 | 3.8e-5 (40), 0.119 / 0.115 / 0.180 | 4.4e-5 (46), 0.118 / 0.115 / 0.183 |
| 1408 @3.0 | 3.07e-4 (322), 0.225 / 0.212 / 0.389 | 1.81e-4 (190), 0.363 / 0.252 / 1.510 | **1.79e-4 (188), 0.281 / 0.252 / 0.441** | 1.87e-4 (196), 0.265 / 0.251 / 0.439 | 1.94e-4 (203), 0.267 / 0.251 / 0.431 |
| 256 @3.5 | 2.8e-5 (29), 0.049 / 0.049 / 0.068 | 1.5e-5 (16), 0.087 / 0.084 / 0.129 | 1.4e-5 (15), 0.086 / 0.083 / 0.123 | 1.6e-5 (17), 0.083 / 0.081 / 0.111 | 1.7e-5 (18), 0.084 / 0.081 / 0.115 |

* 1408: with 12 front iterations the p99 drops from 1.51 to 0.44 ms and the mean from 0.363 to 0.281 ms at the same
  FER (188 vs 190 errors). Frames that converge between iterations 8 and 12 no longer pay the host round trip and tail
  setup. Longer fronts (17, 27) save little more and start to cost FER at the lower Eb/N0 (fewer learned rounds).
* 704 / 256: differences are within noise; front 12 is used for all codes as the new default.
* New best (front 12, cap ~100): FER 4.4e-5 / 1.79e-4 / 1.4e-5 at 0.124 / 0.281 / 0.086 ms mean, 0.21 / 0.44 / 0.12 ms
  p99. vs the original BP-SGT 5x10 decoder (exp6: 4.78 / 9.66 / 3.94 ms mean, 14.5 / 28.5 / 6.55 ms p99):
  **39x / 34x / 46x lower mean, 70x / 65x / 53x lower p99**, at FER 2.4x / 2.5x / 2.6x below BP-SGT 5x40
  (exp10: 1.04e-4 / 4.54e-4 / 3.6e-5).
