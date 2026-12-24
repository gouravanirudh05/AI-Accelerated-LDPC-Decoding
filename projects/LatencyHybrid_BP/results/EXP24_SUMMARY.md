# Experiment 24 summary (T4, 2026-12-24; kernel gouravanirudh/lh-ldpc-exp24-t4)

Question: does the learned GNN matter, or does any perturbation of the copies give the gain? Same decoder for all rows:
RegBP layered front 12 iterations, then K copies (copy 0 plain), 2 perturbation rounds of 3 iterations, plain
continuation to ~100 iterations, ML (correlation) selection, B = 1 graphed tail. No training. >= 300 frame errors per point
(about +/-12 % per FER). Frames are seeded per Eb/N0 point and batch, so all K = 4 rows see the same frames (the K = 16 rows used batch 1024, i.e. other frames; exp25 uses batch 4096 everywhere).

The learned rows were missing from the first run (model directory not passed: my mistake) and were re-run on the
same frames in exp24b (`gouravanirudh/lh-ldpc-exp24b-t4`); its layered BP(200) row reproduced the exp24 error counts
exactly (same frames, same decoder).

Untrained perturbations:
* tilt = PriorTilt-style sparse random-sign offsets on unreliable bits (theta 2, pi 0.3, c1 0.5, c2 1);
* gauss s = noise-aided ensemble, s * rms(llr) * N(0,1) on every bit of copies 1..K-1.

## FER / FER of layered BP(200) (same session, same frames)
| code, Eb/N0 | BP(200) FER | tilt K4 | gauss .3 K4 | gauss .6 K4 | tilt K16 | gauss .3 K16 | learned K4 (exp24b, same frames) |
|---|---|---|---|---|---|---|---|
| 704, 3.25 | 1.35e-3 | 0.79 | **0.69** | 0.76 | 0.86 | 0.79 | 0.93 |
| 704, 3.5 | 2.14e-4 | 0.66 | 0.61 | **0.59** | 0.72 | 0.66 | 0.94 |
| 1408, 2.75 | 4.20e-3 | 0.98 | 0.95 | 0.97 | **0.90** | 0.92 | 0.94 |
| 1408, 3.0 | 2.35e-4 | 0.97 | **0.89** | 0.91 | 0.94 | 0.89 | 0.86 |
| 256, 2.5 | 3.51e-3 | 0.95 | 0.95 | 0.94 | 0.93 | **0.89** | 0.89 |
| 256, 3.0 | 2.90e-4 | 0.87 | 0.95 | 0.93 | 0.85 | **0.80** | 0.89 |

## B = 1 mean / p99 ms
| code, Eb/N0 | BP(200) | tilt K4 | gauss .3 K4 | gauss .3 K16 |
|---|---|---|---|---|
| 704, 3.25 | 0.096 / 0.161 | 0.133 / 0.239 | 0.131 / 0.217 | 0.130 / 0.192 |
| 704, 3.5 | 0.087 / 0.152 | 0.122 / 0.199 | 0.123 / 0.197 | 0.121 / 0.200 |
| 1408, 2.75 | 0.313 / 0.955 | 0.336 / 1.60 | 0.335 / 1.55 | 0.334 / 1.70 |
| 1408, 3.0 | 0.227 / 0.416 | 0.262 / 0.453 | 0.262 / 0.449 | 0.261 / 0.453 |
| 256, 2.5 | 0.064 / 0.198 | 0.103 / 0.790 | 0.102 / 0.658 | 0.100 / 0.621 |
| 256, 3.0 | 0.051 / 0.084 | 0.084 / 0.117 | 0.085 / 0.139 | 0.106 / 0.200 |

Cross-code transfer (exp24b): the 1408 model on 704 gives 1.25e-3 / 2.00e-4 (native 1.25e-3 / 2.01e-4) and the 704 model
on 1408 4.00e-3 / 2.05e-4 (native 3.93e-3 / 2.03e-4). Not a transfer claim: the native model is itself barely better than
BP, so equal FER more likely means the offsets change little (checked by the exp25 diagnostics).

Learned-row B = 1 mean / p99 (exp24b): 704 0.128 / 0.213, 0.120 / 0.206; 1408 0.350 / 2.38, 0.260 / 0.448;
256 0.104 / 1.16, 0.082 / 0.129 ms (low-Eb/N0 p99 above the noise copies' 1.55 / 0.66 ms: one module call per round).

## Findings
* **The learned GNN is not better than untrained noise.** Same frames: on 704 noise-aided copies give 0.61-0.69x of
  BP(200), the learned module 0.93-0.94x; on 1408 / 256 they are within noise of each other (0.86-0.95x). This corrects
  the exp3/exp4 conclusion ("random copies give nothing"), which was measured under the old first-to-converge rule.
* K = 16 is not better than K = 4 for random perturbations: with only 2 perturbation rounds of 3 iterations followed by a
  plain continuation, extra copies do not find extra codewords. Ensemble scaling needs a different design.
* Random offsets cost no module call, yet the tail latency is similar to the learned tail at the operating points; at low
  Eb/N0 the p99 (1408: 1.55 ms, 256: 0.66 ms) is still above plain BP's.
