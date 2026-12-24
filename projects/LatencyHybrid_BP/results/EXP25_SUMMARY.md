# Experiment 25 (2026-12-24): a copy-count bug, then the noise-ensemble sweep re-run

## Bug found by the exp25 diagnostics
`lh.engine.Runner.__init__` stored its block size (check_every) in `self.K`, and `lh.parallel.KRunner` (a Runner
subclass) set its copy count `self.K` *before* calling `super().__init__`, so the base class overwrote it. Every
batched K-copy tail since exp3 therefore ran **check_every copies** instead of K:
* exp3-exp8 (Tr = 5): 5 copies whatever K was requested -- this, not "training concentrated the correction in one
  copy", is why K = 4 / 8 / 16 gave identical results in exp3;
* PersistentHybrid / FastHybridB1 batched path (check_every = Tr = 3), exp9-exp25: 3 copies (copy 0 + 2 perturbed);
* the B = 1 graphed path (lh/fastb1.py, exp22-25) builds its own buffers with the requested K = 4, so B = 1 latency
  (exp22+) was measured with 4 copies while FER came from 3 copies;
* training (lh.train.train_kway) does not use KRunner: the learned models were trained with 4 copies.
Found on the T4 (`exp25_debug.py`, kernel gouravanirudh/lh-ldpc-exp25dbg-t4): per-row state showed copy ids 0,1,2
repeating for K = 4 and K = 16. Fixed by renaming the block size to `Runner.blk`; regression test in
tests/test_mp.py ("KRunner keeps K = 4 / 16 copies"), passing on the Kaggle CPU smoke.

All hybrid FER numbers from exp3 to exp25 are therefore for 3 (or 5) copies, not the stated K. They are still valid
measurements of that (smaller) ensemble; the K = 16 vs K = 4 comparisons in exp24 / first exp25 run are void.
The buggy first run is kept in `exp25_t4_buggyK3/`.

## What the buggy run still shows (3 copies, same frames, >= 300 errors)
* Keeping the noise in the copies for the whole tail (one fixed draw, or re-drawn every round) is **worse than plain
  layered BP(200)** (704: 1.73e-3 vs 1.35e-3; 1408: 5.24e-3 vs 4.20e-3; 256: 4.1e-3 vs 3.5e-3); the perturbed copies
  then almost never converge (any_pert_conv 5-18 % of tail frames vs 38-70 % with the cleared design).
* Learned module offsets: rms about 0.25-0.30 x rms(llr) on 704, 0.13-0.20 on 1408, 0.35-0.41 on 256 -- not tiny;
  perturbed copies converge to a codeword copy 0 lacks in 28-40 % of tail frames (noise copies, cleared: 16-30 %).

The re-run with the fix (gouravanirudh/lh-ldpc-exp25-t4, version 2) repeats the sweep with real K = 4 / 16.

## Re-run with the fix (gouravanirudh/lh-ldpc-exp25-t4 v2; real K; same frames for every row; >= 300 errors
except 704 @3.5 dB K = 16, which reached the 4.2M-frame cap with 233 / 238 errors)

FER / FER of layered BP(200):
| code, Eb/N0 | BP(200) | learned K4 | gauss .3 K4 | gauss .6 K4 | **gauss .3 K16** | gauss .6 K16 | gauss .3 K4 kept | gauss .3 K16 kept | gauss .3 K16 re-drawn |
|---|---|---|---|---|---|---|---|---|---|
| 704, 3.25 | 1.35e-3 | 0.68 | 0.60 | 0.62 | **0.39** | 0.39 | 1.27 | 1.24 | 1.26 |
| 704, 3.5 | 2.14e-4 | 0.70 | 0.50 | 0.46 | **0.26** | 0.26 | 1.33 | 1.16 | 1.18 |
| 1408, 2.75 | 4.20e-3 | 0.88 | 0.89 | 0.92 | **0.72** | 0.73 | 1.25 | 1.24 | 1.24 |
| 1408, 3.0 | 2.35e-4 | 0.82 | 0.83 | 0.83 | **0.56** | 0.57 | 1.33 | 1.31 | 1.30 |
| 256, 2.5 | 3.51e-3 | 0.84 | 0.88 | 0.89 | **0.64** | 0.66 | 1.12 | 0.86 | 0.97 |
| 256, 3.0 | 2.90e-4 | 0.82 | 0.80 | 0.85 | **0.55** | 0.58 | 1.08 | 0.72 | 0.86 |

B = 1 mean / p99 ms (graphed B = 1 path, 1000 frames per point):
| code, Eb/N0 | BP(200) | learned K4 | gauss .3 K4 | gauss .3 K16 |
|---|---|---|---|---|
| 704, 3.25 | 0.097 / 0.161 | 0.132 / 0.244 | 0.133 / 0.213 | 0.136 / 0.207 |
| 704, 3.5 | 0.087 / 0.149 | 0.129 / 0.215 | 0.126 / 0.201 | 0.128 / 0.201 |
| 1408, 2.75 | 0.312 / 0.944 | 0.355 / 2.52 | 0.335 / 1.64 | 0.338 / 1.82 |
| 1408, 3.0 | 0.230 / 0.420 | 0.263 / 0.452 | 0.263 / 0.479 | 0.264 / 0.460 |
| 256, 2.5 | 0.065 / 0.196 | 0.109 / 1.31 | 0.111 / 0.733 | 0.105 / 0.719 |
| 256, 3.0 | 0.053 / 0.088 | 0.087 / 0.148 | 0.088 / 0.163 | 0.087 / 0.135 |

Findings:
* **The ensemble scales with K.** 16 noise-aided copies (sigma 0.3 or 0.6, two 3-iteration perturbation rounds, then
  cleared) give 0.26-0.39x of BP(200) on 704, 0.56-0.72x on 1408 and 0.55-0.64x on 256, at the same B = 1 mean as
  4 copies (16 copies of one frame fill the idle GPU at B = 1): +0.04 ms mean over plain BP at the operating points.
* **The learned GNN (4 copies, as trained) is no better than 4 noise copies** (704: 0.68-0.70 vs 0.46-0.60; 1408 / 256:
  within noise) and its low-Eb/N0 p99 is higher (one module call per round).
* Keeping the noise for the whole tail (fixed or re-drawn) is worse than plain BP: the perturbed copies stop
  converging. Perturb briefly, then clear.
* Diagnostics (copies 1-3; the copy-0 column of the offset diagnostic is measured before copy 0 is masked to zero and is
  ignored): learned offsets are 0.13-0.36 x rms(llr); its perturbed copies converge more often than noise copies
  (some perturbed copy converged in 69-75 % of tail frames vs 28-47 %), yet its FER is no better. Why (wrong valid
  codewords stopping the frame early?) is not measured yet: the next run classifies every frame error.
* Low-Eb/N0 p99 is still above plain BP's (1408 at 2.75 dB: 1.8 vs 0.94 ms; 256 at 2.5 dB: 0.72 vs 0.20 ms).
