# Experiment 26 summary (T4, 2026-12-24; kernel gourasri/lh-ldpc-exp26-t4)

Noise-aided ensemble scaling (untrained): front 12 layered iterations; unsolved frames get K copies (copy 0 plain),
Gaussian noise sigma x rms(llr) on copies 1..K-1 for the perturbation rounds (3 iterations each), then removed;
plain continuation to ~100 iterations; ML selection. Same frames for every row (batch 4096, seeded per point);
>= 300 frame errors except 704 @3.5 dB (4.2M-frame cap: 157-252 errors). Full log: `exp26_t4/`.

## FER / FER of layered BP(200), sigma 0.3, 2 rounds
| code, Eb/N0 | BP(200) FER | K = 16 | K = 32 | K = 64 |
|---|---|---|---|---|
| 704, 3.25 | 1.35e-3 | 0.39 | 0.33 | **0.30** |
| 704, 3.5 | 2.14e-4 | 0.26 | 0.20 | **0.17** (157 errors) |
| 1408, 2.75 | 4.20e-3 | 0.72 | 0.65 | **0.60** |
| 1408, 3.0 | 2.35e-4 | 0.56 | 0.46 | **0.39** |
| 256, 2.5 | 3.51e-3 | 0.64 | 0.51 | **0.46** |
| 256, 3.0 | 2.90e-4 | 0.55 | 0.48 | **0.40** |

Each doubling of K multiplies FER by about 0.83-0.90 (diminishing but steady returns up to K = 64).
sigma 0.45 is within noise of sigma 0.3 at every K; 1 or 3 perturbation rounds are within noise of 2.

## B = 1 mean / p99 ms
| code, Eb/N0 | BP(200) | K = 16 | K = 32 | K = 64 |
|---|---|---|---|---|
| 704, 3.25 | 0.094 / 0.159 | 0.132 / 0.224 | 0.134 / 0.203 | 0.137 / 0.208 |
| 704, 3.5 | 0.087 / 0.159 | 0.124 / 0.198 | 0.127 / 0.240 | 0.128 / 0.204 |
| 1408, 2.75 | 0.313 / 0.948 | 0.335 / 1.81 | 0.353 / 2.19 | 0.386 / 2.93 |
| 1408, 3.0 | 0.228 / 0.419 | 0.264 / 0.468 | 0.266 / 0.453 | 0.273 / 0.456 |
| 256, 2.5 | 0.064 / 0.194 | 0.107 / 0.744 | 0.106 / 0.700 | 0.108 / 0.802 |
| 256, 3.0 | 0.051 / 0.084 | 0.089 / 0.145 | 0.090 / 0.124 | 0.089 / 0.127 |

* At B = 1 the K copies of one frame share the GPU: K = 64 costs about the same mean as K = 16 (+0.00-0.05 ms) on
  704 / 256; on 1408 (1536 bits x 64 copies) the low-Eb/N0 tail grows (p99 1.8 -> 2.9 ms).
* Large-batch throughput of K = 16 / 64 is not measured here (exp27 adds B = 4096 throughput).
