# Exp 27 -- learned noise proposal (NoiseNet) vs Gaussian noise ensemble (T4, gouravanirudh/lh-ldpc-exp27-t4, 2026-12-24)

Question: can a learned, per-bit noise proposal (NoiseNet: OffsetNet body, 8.4k params, one call per hard frame,
output = per-bit noise scale and mean shared by all copies, each copy draws its own noise) beat the untrained
Gaussian ensemble (sigma 0.3 x rms(llr)) at equal copies K? Gate: better FER at equal K and equal B = 1 p99,
same frames, on >= 2 codes.

Setup: front 12 + 3 plain layered iterations, 2 perturbation rounds of 3, then perturbation cleared and plain
continuation to cap ~100; copy 0 always plain; ML selection. Training: 25 min per code at K = 16, batch 32 (16 for
1408) of frames failing after 15 iterations, winner-takes-all loss (min over perturbed copies of final-iteration BCE).
FER: >= 300 frame errors or 4.2M frames, all rows on the same frames (batch 4096). B = 1: 1000 frames.

## Result: gate failed

FER (frame errors):

| code, Eb/N0 | BP(200) | Gauss K16 | NoiseNet untrained K16 | NoiseNet trained K16 | Gauss K4 | NoiseNet trained K4 |
|---|---|---|---|---|---|---|
| 704, 3.25 | 1.35e-3 (305) | 5.23e-4 (302) | 5.18e-4 (301) | 5.31e-4 (300) | 8.10e-4 (302) | 8.60e-4 (303) |
| 704, 3.5 | 2.14e-4 (300) | 5.56e-5 (233) | 5.56e-5 (233) | 5.72e-5 (240) | 1.07e-4 (300) | 1.01e-4 (300) |
| 1408, 2.75 | 4.20e-3 (310) | 3.04e-3 (311) | 3.07e-3 (314) | 3.04e-3 (311) | 3.75e-3 (307) | 3.88e-3 (302) |
| 1408, 3.0 | 2.35e-4 (300) | 1.31e-4 (300) | 1.31e-4 (300) | 1.40e-4 (300) | 1.96e-4 (300) | 2.04e-4 (301) |
| 256, 2.5 | 3.51e-3 (302) | 2.25e-3 (304) | 2.17e-3 (302) | 2.26e-3 (306) | 3.08e-3 (315) | 3.17e-3 (312) |
| 256, 3.0 | 2.90e-4 (304) | 1.59e-4 (300) | 1.59e-4 (300) | 1.68e-4 (300) | 2.32e-4 (301) | 2.29e-4 (302) |

* Sanity: untrained NoiseNet == Gaussian K16 within noise everywhere (it is the same decoder; small differences come
  from different random draws).
* Trained NoiseNet: equal to Gaussian at both K on every code (differences <= 7%, inside +-12% MC noise at 300 errors).
* B = 1 mean / p99 are equal too (e.g. 704 @ 3.5 dB: 0.121 / 0.212 Gauss vs 0.128 / 0.224 trained).

## Why: training did not find a useful proposal, and FER is insensitive to the noise level

Training was unstable on two of three codes:
* 704: scale stayed ~sigma0 for 13 min, then ran to the upper clamp (7.4 x sigma0; offset rms 2.2 x llr rms).
* 1408: scale collapsed to the lower clamp (0.05 x sigma0) within 400 steps and the mean hit its clamp (|mean| 3):
  a deterministic bias, offset rms 3.0 x llr rms.
* 256: settled at ~0.4 x sigma0 (offset rms 0.12 x llr rms).
The fraction of training frames with a correct perturbed copy stayed noisy (batch 32) and did not trend up.

Yet the three trained models -- offset rms 0.12, 2.2 and 3.0 x llr rms, i.e. 25x apart -- all give the Gaussian
ensemble's FER. With copy 0 plain, perturbation cleared after 2 rounds and ML selection, the perturbation only has to
kick a copy out of BP's attractor; its size and shape barely matter (consistent with Exp 26: sigma 0.3 == 0.45).
A learned per-bit proposal has little to win in this decoder, and the winner-takes-all signal from 16-32 hard frames
per step is too weak to find what there is.

## Error classes (what is left to win)

Frame errors of the K16 Gaussian ensemble split into (a) ML-certified (decoded codeword has higher channel correlation
than the transmitted one: no decoder can fix these), (b) wrong codeword with lower correlation than the truth, (c) no
codeword found:

| code, Eb/N0 | (a) ML-certified | (b) wrong cw, lower corr | (c) no codeword | errors |
|---|---|---|---|---|
| 704, 3.5 | 12 (5%) | 39 (17%) | 182 (78%) | 233 |
| 1408, 3.0 | 1 (0.3%) | 10 (3%) | 289 (96%) | 300 |
| 256, 3.0 | 45 (15%) | 40 (13%) | 215 (72%) | 300 |

Layered BP(200) for comparison: 704 @ 3.5 dB 3 / 10 / 287; 1408 @ 3.0 dB 0 / 6 / 294; 256 @ 3.0 dB 25 / 18 / 261.
Most remaining errors are still "no codeword found": the ensemble is far from ML on 704 and 1408 (ML-certified errors
are 5% and 0.3% of the total), so a stronger search could still cut FER several-fold; on 256 it is closer (15%).

## Throughput at B = 4096 (copies cost compute once the GPU is full)

| code @ Eb/N0 | BP(200) | Gauss K16 | Gauss K4 | trained NoiseNet K16 |
|---|---|---|---|---|
| 704 @ 3.5 | 747k cw/s | 384k (0.51x) | 436k (0.58x) | 339k |
| 1408 @ 3.0 | 117k | 102k (0.87x) | 104k | 99k |
| 256 @ 3.0 | 924k | 477k (0.52x) | 569k (0.62x) | 436k |

Copies are only made for frames still failing after the front, so K16 costs 0.5-0.9x of plain BP's throughput, not
1/16. The NoiseNet call costs a further ~10%.

## Consequence

The learned component (OffsetNet in Exp 24/25, NoiseNet here) does not beat untrained noise at equal K. The decoder's
gains come from: the GPU engine (persistent / register kernels, CUDA graphs), compute only on hard frames, K parallel
copies at B = 1, perturb-then-clear, copy 0 plain and ML selection -- none of them learned.
