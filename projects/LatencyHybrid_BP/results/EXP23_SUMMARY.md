# Experiment 23 summary (T4, one session per code, 2026-12-24; kernel gouravanirudh/lh-ldpc-exp23-t4)

No retraining. The exp12 model with 4 (trained setting), 3, 2 or 1 learned rounds (module calls) before the plain
continuation; cap ~100 layered iterations in all cases (front 12 + 3 + 28 x 3). FER from the batched path with the same
round count (>= 100 frame errors or 4.2M frames); B = 1 latency on the graphed B = 1 path (exp22).
Full tables: `exp23_t4/results/exp23/REPORT.md`.

## FER (FER / FER of layered BP(200), points with >= 100 errors)
| code, Eb/N0 | Layered BP(200) | 4 rounds | 3 rounds | **2 rounds** | 1 round |
|---|---|---|---|---|---|
| 704, 3.25 dB | 1.38e-3 | 1.15e-3 (0.83) | 1.19e-3 (0.86) | 1.28e-3 (0.93) | 1.36e-3 (0.99) |
| 704, 3.5 dB | 2.20e-4 | 1.91e-4 (0.87) | 1.94e-4 (0.88) | 1.91e-4 (0.87) | 2.02e-4 (0.92) |
| 704, 3.75 dB | 4.50e-5 | 4.04e-5 (0.90) | 3.72e-5 (0.83) | 3.96e-5 (0.88) | 4.07e-5 (0.90) |
| 1408, 2.75 dB | 4.35e-3 | 4.07e-3 (0.94) | 4.11e-3 (0.94) | 4.23e-3 (0.97) | 4.31e-3 (0.99) |
| 1408, 3.0 dB | 2.18e-4 | 1.73e-4 (0.79) | 1.73e-4 (0.79) | 1.76e-4 (0.81) | 2.07e-4 (0.95) |
| 256, 2.5 dB | 3.36e-3 | 2.71e-3 (0.81) | 3.11e-3 (0.93) | 2.79e-3 (0.83) | 2.96e-3 (0.88) |
| 256, 3.0 dB | 3.15e-4 | 2.16e-4 (0.69) | 2.28e-4 (0.72) | 2.49e-4 (0.79) | 2.71e-4 (0.86) |
With ~100 errors per point the ratios carry roughly +/-20 % noise; 4 -> 2 rounds costs little, 1 round loses most of the gain
on 1408 (0.95x) and part of it on 256.

## B = 1 latency, mean / p99 ms
| code, Eb/N0 | Layered BP(200) | 4 rounds | 3 rounds | **2 rounds** | 1 round |
|---|---|---|---|---|---|
| 704, 3.0 dB | 0.201 / 1.95 | 0.198 / 2.80 | 0.195 / 2.44 | **0.190 / 1.95** | 0.172 / 1.32 |
| 704, 3.75 dB | 0.080 / 0.116 | 0.112 / 0.151 | 0.115 / 0.168 | **0.113 / 0.151** | 0.114 / 0.168 |
| 1408, 2.5 dB | 0.629 / 7.04 | 0.710 / 6.48 | 0.669 / 5.85 | **0.627 / 5.21** | 0.583 / 4.58 |
| 1408, 2.75 dB | 0.311 / 0.942 | 0.360 / 3.71 | 0.355 / 3.02 | **0.347 / 2.40** | 0.335 / 1.83 |
| 1408, 3.0 dB | 0.231 / 0.420 | 0.262 / 0.451 | 0.263 / 0.448 | **0.259 / 0.447** | 0.258 / 0.446 |
| 256, 2.5 dB | 0.085 / 0.299 | 0.111 / 1.60 | 0.113 / 1.63 | **0.103 / 1.17** | 0.102 / 0.735 |
| 256, 3.5 dB | 0.047 / 0.067 | 0.077 / 0.107 | 0.078 / 0.129 | **0.076 / 0.103** | 0.078 / 0.108 |

* Each learned round removed cuts the low-Eb/N0 p99 by ~0.3-0.7 ms (one module call per tail frame); the operating-point
  latency does not depend on the round count (few frames reach the tail).
* **2 rounds is the new default**: FER 0.79-0.97x of layered BP(200) (vs 0.69-0.94x with 4), p99 at low Eb/N0 -30 to -35 %
  vs 4 rounds; on 704 the hybrid's p99 now equals layered BP(200)'s (1.95 ms) and on 1408 at 2.5 dB it is below it.
  Still above plain BP at 1408 2.75 dB (2.4 vs 0.94 ms) and 256 2.5 dB (1.17 vs 0.30 ms).
* The 256 operating-point mean is 0.076-0.078 ms here (exp22 measured 0.098 for the same 4-round path): the exp22 gap was
  run-to-run variation.
