# Experiment 18 summary (T4, one session per code, 2026-12-23; kernel gouravanirudh/lh-ldpc-exp18-t4)

No training. FER curves at five Eb/N0 points per code (frames until >= 100 frame errors, at most 4.2M frames; 1M for
the SGT rows) and B = 1 latency (1000 frames) at every point. Same frames for every decoder at a point.
Decoders: flooding fused BP(200); row-layered BP(25) / BP(200) on the register-resident kernel + CUDA graph (exp16);
the trained BP-SGT 5x40 on fused BP (best-FER SGT schedule); LatencyHybrid (exp17 default: 12 plain layered
iterations in one graphed launch, then K = 4 learned copies, exp12 model) at caps 100 and 200.
Full tables and plots: `exp18_t4/results/exp18/REPORT.md`, `curves_<code>.png`.

## FER (points with >= 100 frame errors in bold where a ratio is quoted)
| code, Eb/N0 | Layered BP(200) | BP-SGT 5x40 | LH cap 100 | LH cap 200 | LH cap 100 vs BP(200) / vs SGT 5x40 |
|---|---|---|---|---|---|
| 704, 3.25 dB | 1.38e-3 | 3.20e-3 | 1.42e-3 | 1.02e-3 | 1.03x / 0.44x |
| 704, 3.5 dB | 2.20e-4 | 5.54e-4 | 1.91e-4 | 1.36e-4 | 0.87x / 0.34x |
| 704, 3.75 dB | 4.50e-5 | 9.44e-5 | 3.96e-5 | 2.87e-5 | 0.88x / 0.42x |
| 1408, 2.75 dB | 4.35e-3 | 5.74e-3 | 4.01e-3 | 3.49e-3 | 0.92x / 0.70x |
| 1408, 3.0 dB | 2.18e-4 | 4.57e-4 | 1.71e-4 | 1.46e-4 | 0.78x / 0.37x |
| 256, 3.0 dB | 3.15e-4 | 4.65e-4 | 2.26e-4 | 1.77e-4 | 0.72x / 0.49x |
| 256, 2.5 dB | 3.36e-3 | 5.06e-3 | 2.71e-3 | 2.24e-3 | 0.81x / 0.54x |

* LatencyHybrid has the lowest FER of all decoders at every point with enough errors (cap 200 best, cap 100 second).
* Against the strongest BP baseline (row-layered SPA at cap 200) the gain is modest: LH cap 100 is 0.72-0.92x its FER
  (LH cap 200: 0.53-0.80x). Against BP-SGT 5x40 it is 0.34-0.70x. Flooding BP(200) is worse than layered BP(200).
* High-SNR points (704 4.0 dB, 1408 3.25-3.5 dB, 256 >= 3.5 dB) have fewer than 100 errors; no ratios quoted there.

## B = 1 latency (mean / p99 ms)
| code, Eb/N0 | Layered BP(200) | BP-SGT 5x40 | LH cap 100 |
|---|---|---|---|
| 704, 3.0 dB (FER ~1e-2) | 0.133 / 1.17 | 0.841 / 15.2 | 0.521 / 6.68 |
| 704, 3.75 dB | 0.081 / 0.119 | 0.469 / 0.589 | 0.132 / 0.184 |
| 1408, 2.5 dB (FER ~5e-2) | 0.623 / 7.03 | 1.668 / 19.2 | 1.304 / 13.8 |
| 1408, 3.0 dB | 0.226 / 0.422 | 0.552 / 0.758 | 0.278 / 0.456 |
| 256, 2.5 dB | 0.063 / 0.196 | 0.634 / 4.12 | 0.310 / 4.04 |
| 256, 3.5 dB | 0.047 / 0.071 | 0.479 / 0.680 | 0.087 / 0.150 |

* At and above the operating points LH costs 0.04-0.05 ms more than layered BP(200) and is 3.4-5.5x faster than
  BP-SGT 5x40 (mean), with lower FER than both.
* **Weak spot: low Eb/N0.** When many frames fail (FER >= 1e-2), LH's mean and p99 are 2-6x those of layered BP(200)
  (e.g. 704 at 3.0 dB: p99 6.7 vs 1.2 ms). Cause: every frame that BP cannot solve runs the host-driven K-copy tail to
  its cap, and a tail iteration is about 3x more expensive than an iteration of the register-resident kernel (older
  per-iteration kernel, CUDA-graph replay plus a host sync every 3 iterations). Still 1.4-2.3x better than BP-SGT 5x40.
* Next: move the plain continuation of the tail (everything after the 4 perturbation rounds) into one warm-started
  register-resident launch with a device-side "any copy converged" stop -> no host syncs, cheaper iterations.
