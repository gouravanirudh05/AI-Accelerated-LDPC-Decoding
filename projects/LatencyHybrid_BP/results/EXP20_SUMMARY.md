# Experiment 20 summary (T4, one session per code, 2026-12-24; kernel gouravanirudh/lh-ldpc-exp20-t4, version 3)

No training. New: `lh/regkernel.RoundKernel` -- every block of the K = 4 tail (the 3 plain iterations before the first
learned round and each learned round's 3 iterations) runs in ONE register-resident launch per block, including the round
statistics the module reads (min / max L, sign flips) and the KRunner stopping rule (a converged copy is frozen; copy 0
stops the frame; from the last learned iteration on any copy, including copies converged earlier). The module calls
between rounds and the warm-started continuation (exp19) are unchanged. Versions 1 and 2 of the kernel did not compile
(a scalar/boolean mix, then the copy-0 flag named like the tile-0 message block); version 3 is the measured one.
Full tables: `exp20_t4/results/exp20/REPORT.md`.

Validation (16384 frames at the lowest Eb/N0, round kernel vs per-iteration tail): same frame errors (118/118, 596/596,
56/57); 118 / 102 / 17 frames end with other bits (failing frames), 28 / 20 / 7 with another iteration count.

FER: unchanged within noise at every point (e.g. cap 100 at the op points: 3.91e-5 vs 3.99e-5, 1.78e-4 vs 1.71e-4,
2.26e-4 vs 2.22e-4 at 256 3.0 dB).

B = 1 latency, mean / p99 ms (cap 100; warm tail = exp19 path, same session):
| code, Eb/N0 | Layered BP(200) | warm tail | warm tail + round kernel |
|---|---|---|---|
| 704, 3.0 dB | 0.137 / 1.17 | 0.333 / 5.43 | 0.292 / 4.94 |
| 704, 3.75 dB | 0.081 / 0.119 | 0.119 / 0.157 | 0.116 / 0.162 |
| 1408, 2.5 dB | 0.626 / 7.09 | 0.995 / 8.76 | 0.950 / 8.20 |
| 1408, 2.75 dB | 0.311 / 0.946 | 0.414 / 6.07 | 0.407 / 5.61 |
| 1408, 3.0 dB | 0.226 / 0.427 | 0.269 / 0.449 | 0.270 / 0.450 |
| 256, 2.5 dB | 0.063 / 0.193 | 0.186 / 3.93 | 0.179 / 3.81 |

* Correct, but a small gain: -3 to -12 % mean and -3 to -9 % p99 at low Eb/N0, nothing at the op points. The tail
  iterations themselves are not where a tail frame spends most of its time. Exp 21 profiles the stages of a tail frame
  (front, each block, module, continuation, host-side work) to find out what is.
