# Experiment 19 summary (T4, one session per code, 2026-12-24; kernel gouravanirudh/lh-ldpc-exp19-t4)

No training. Same protocol as exp18 (5 Eb/N0 points, >= 100 frame errors or 4.2M frames, B = 1 latency at every point).
New: `lh/regkernel.WarmTail` -- after the 4 perturbation rounds of the K = 4 tail, every remaining (plain) iteration of
all copies runs in ONE warm-started register-resident launch; a frame stops on the device as soon as any of its copies
satisfies all checks (per-frame atomic flag), no host syncs. Same stopping rule as before (CPU test: identical
decisions and iteration counts in emulation). Full tables: `exp19_t4/results/exp19/REPORT.md`.

Validation on the GPU (16384 frames at the lowest Eb/N0): same frame-error counts (123/123, 596/595, 57/57); 118 / 89 / 12
frames end with other bits -- almost all of them failing frames in both runs (soft state of an unsolved frame after a
different number of sibling iterations); 22 / 23 / 4 frames with another iteration count.

## FER: unchanged (within noise) -- LH warm cap 100 vs host tail cap 100 at the points with >= 100 errors
704: 6.35e-3 / 1.23e-3 / 1.93e-4 / 3.72e-5 vs 6.29e-3 / 1.31e-3 / 1.91e-4 / 4.12e-5; 1408: 4.13e-2 / 3.94e-3 / 1.71e-4 vs
4.10e-2 / 4.07e-3 / 1.71e-4; 256: 2.71e-3 / 2.30e-4 vs 2.49e-3 / 2.28e-4.

## B = 1 latency, mean / p99 ms
| code, Eb/N0 | Layered BP(200) | LH cap 100, host tail | LH cap 100, warm tail | LH cap 200, host tail | LH cap 200, warm tail |
|---|---|---|---|---|---|
| 704, 3.0 dB | 0.136 / 1.18 | 0.511 / 6.50 | **0.321 / 5.92** | 0.673 / 6.63 | **0.336 / 5.67** |
| 704, 3.75 dB | 0.081 / 0.118 | 0.133 / 0.212 | **0.121 / 0.189** | 0.146 / 0.189 | 0.129 / 0.183 |
| 1408, 2.5 dB | 0.624 / 7.02 | 1.288 / 13.7 | **0.999 / 8.75** | 1.780 / 24.8 | **1.134 / 12.5** |
| 1408, 3.0 dB | 0.227 / 0.420 | 0.285 / 0.479 | **0.278 / 0.487** | 0.310 / 0.497 | 0.275 / 0.454 |
| 256, 2.5 dB | 0.064 / 0.194 | 0.310 / 4.04 | **0.187 / 3.98** | 0.486 / 4.08 | **0.193 / 4.16** |
| 256, 3.5 dB | 0.051 / 0.099 | 0.086 / 0.116 | **0.081 / 0.127** | 0.092 / 0.123 | 0.079 / 0.110 |

* Mean latency at low Eb/N0: -37 % (704), -22 % (1408), -40 % (256) for cap 100; cap 200 now costs about the same as
  cap 100 (-50 % / -36 % / -60 %), so the better-FER cap 200 is affordable. At the operating points -3 to -9 %.
* p99 at low Eb/N0 barely moves on 704 / 256 (5.9 / 4.0 ms) and drops 36 % on 1408 (13.7 -> 8.7 ms): the p99 frame is
  now a frame that enters the tail and spends most of its time in the host-driven perturbation phase (3 plain + 4
  rounds x 3 iterations on the older per-iteration kernel, 4 module calls, a host sync per block), not in the plain
  continuation. Layered BP(200) is still 1.4-5x better on p99 there.
* Caveat for the write-up: 5G eMBB link adaptation targets ~10 % BLER on the first transmission (HARQ), i.e. the
  low-Eb/N0 end of these curves; there plain layered BP on the register-resident kernel is the latency winner and the
  hybrid's FER gain is small (0.81-0.85x). The hybrid's case is the low-FER regime (URLLC-like targets, 1e-4 and below).
