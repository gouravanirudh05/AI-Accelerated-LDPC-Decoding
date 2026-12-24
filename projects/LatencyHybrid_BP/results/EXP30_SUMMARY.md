# Experiment 30: the user's sparse GT, fine-tuned as the learned copy (K = 2): gate FAILED

T4, one session per code, `gourasri/lh-ldpc-exp30-t4`. Decoder: layered BP on the register kernel, front 12 /
T0 15, rounds of 3, cap ~99, 2 perturbation rounds, ML selection. All rows use batch 4096 and the same seeds, so
they see the same frames (the BP(200) counts match Exp 28/29 exactly). >= 300 frame errors per row except where
noted.

## Setup

* SGT = the user's trained `SparseGTBPDecoder` checkpoint (`gourasri/sgt-final-ckpt`), top-k fraction cut to 0.1
  (Exp 29: noise on 10 % of bits = noise on all bits).
* Fine-tuning: 30 min per code, warm start from the checkpoint, inside the exact inference decoder (layered,
  messages kept). Training frames: only frames plain BP still gets wrong at the cap (pool rate 1.3e-2 / 3.6e-3 /
  1.4e-2 at the training band). Unrolled: 2 rounds x 3 iterations with the SGT offset, then 6 plain iterations;
  loss = mean BCE over those 6. AdamW lr 3e-4, cosine.
* Gate (written in EXPERIMENT_LOG.md before the run): fine-tuned SGT K = 2 beats Gauss K = 2 on the same frames,
  exact McNemar p < 0.05, on >= 2 codes, with B = 1 p99 no worse than Gauss K = 16.

## FER (frame errors / frames); ratio to Layered BP(200) in brackets

| decoder | 704 @3.25 | 704 @3.5 | 1408 @2.75 | 1408 @3.0 | 256 @2.5 | 256 @3.0 |
|---|---|---|---|---|---|---|
| Layered BP(200) | 1.35e-3 | 2.14e-4 | 4.20e-3 | 2.35e-4 | 3.51e-3 | 2.90e-4 |
| K = 1 (copy 0 only, same cap) | 1.74e-3 (1.29) | 3.01e-4 (1.41) | 5.24e-3 (1.25) | 3.18e-4 (1.35) | 4.45e-3 (1.27) | 3.83e-4 (1.32) |
| Gauss 0.3, K = 2 | **1.25e-3 (0.93)** | **1.68e-4 (0.79)** | 4.52e-3 (1.08) | 2.50e-4 (1.06) | 3.62e-3 (1.03) | 3.10e-4 (1.07) |
| SGT checkpoint, K = 2 | 1.40e-3 (1.04) | 2.27e-4 (1.06) | 4.48e-3 (1.07) | 2.55e-4 (1.09) | 3.53e-3 (1.01) | 2.87e-4 (0.99) |
| **SGT fine-tuned, K = 2 [gate]** | 1.35e-3 (1.00) | 2.11e-4 (0.99) | 4.58e-3 (1.09) | 2.58e-4 (1.10) | 3.64e-3 (1.04) | 3.10e-4 (1.07) |
| Gauss 0.3, K = 16 | 5.23e-4 (0.39) | 5.56e-5 (0.26) | 3.04e-3 (0.72) | 1.31e-4 (0.56) | 2.25e-3 (0.64) | 1.59e-4 (0.55) |
| Gauss 0.3, K = 64 | 4.00e-4 (0.30) | 3.74e-5 (0.17)* | 2.51e-3 (0.60) | 9.17e-5 (0.39) | 1.60e-3 (0.46) | 1.16e-4 (0.40) |

\* 157 errors in 4.2M frames (frame cap reached).

## Paired comparison on common frames (exact McNemar, "only A wrong / only B wrong")

| | 704 @3.25 | 704 @3.5 | 1408 @2.75 | 1408 @3.0 | 256 @2.5 | 256 @3.0 |
|---|---|---|---|---|---|---|
| fine-tuned SGT vs Gauss K2 | 71/41, p .006 (SGT worse) | 110/43, p < .001 (SGT worse) | 24/22, p .88 | 44/36, p .43 | 38/36, p .91 | 34/34, p 1.0 |
| fine-tuned vs checkpoint | 35/48, p .19 | 33/58, p .011 (fine-tuned better) | 28/23, p .58 | 38/31, p .47 | 41/32, p .35 | 52/32, p .038 (fine-tuned worse) |
| fine-tuned SGT vs K = 1 | 1/68 | 0/84 | 0/44 | 0/55 | 1/54 | 1/59 |

* **Gate: failed.** The fine-tuned SGT copy is never better than one random copy; on 704 it is significantly
  worse at both points; on 1408 and 256 it ties.
* The Exp 29 lean ("SGT nominally better than a random copy on 1408 / 256"): on 1408 it did not survive (the
  checkpoint ties Gauss K2: 24/27, 49/45). On 256 @ 3.0 the **checkpoint is significantly better than a random
  copy** (only-checkpoint 26 vs only-Gauss 46, p .024; FER ratio 0.99 vs 1.07). It is the only one of six points
  where the SGT beats a random copy, one code, uncorrected for ~18 paired tests, and it was not the gate row.
  Fine-tuning removed it (fine-tuned vs checkpoint on 256 @ 3.0: 52/32, p .038, fine-tuned worse).
* The SGT copy does real work over copy 0 alone (0-1 frames lost vs 44-84 gained), as in Exp 29, so the module is
  not inert; it just finds the same frames a random push finds, or fewer.
* Fine-tuning moved the model in both directions (better on 704 @ 3.5, worse on 256 @ 3.0); net it brought the
  704 checkpoint roughly to "no better than plain BP(200)" and did not reach the random copy.

## Training signal

* "SGT copy correct after 12 iterations" on training batches averaged 1.6 % / 0.7 % / 1.8 % (704 / 1408 / 256;
  max 6 / 6 / 12 %) and the loss was flat after the first ~200 steps on all three codes (mean of first 5 logged vs
  last 5: 0.171 -> 0.175, 0.144 -> 0.141, 0.339 -> 0.360). |offset| / |llr| settled at 0.010 / 0.007 / 0.020.
* The negative result is for **this training recipe**. Training and inference differ in two ways: training scored
  the copy after 12 iterations on frames copy 0 still gets wrong after 99, while at inference the SGT copy gets
  ~85 iterations and runs on every frame unconverged at iteration 15 (an easier set: at 704 @ 3.25, copy 0 solved
  791 of 1411 tail frames). A hypothesis, not tested: the training frames were too hard / the horizon too short to
  give a gradient. 95-99 % of the remaining errors on 704 / 1408 are "no codeword found".

## Latency and throughput

| | B = 1 mean / p99 ms, low point | B = 1, high point | throughput B = 4096, low / high point (cw/s) |
|---|---|---|---|
| 704: Gauss K2 / SGT-ft K2 / Gauss K16 | 0.130/0.202, 0.133/0.199, 0.131/0.201 | 0.122/0.228, 0.122/0.205, 0.124/0.227 | 381k/452k, 286k/380k, 303k/410k |
| 1408: same order | 0.335/1.61, 0.354/2.73, 0.333/1.81 | 0.259/0.452, 0.262/0.449, 0.260/0.453 | 83.6k/110k, 46.4k/106k, 42.6k/110k |
| 256: same order | 0.116/0.87, 0.113/1.36, 0.105/0.74 | 0.093/0.134, 0.095/0.142, 0.097/0.163 | 427k/580k, 398k/500k, 282k/471k |

* With k = 10 % the SGT call costs little mean latency (within ~6 % of Gauss K2 at every point; largest gap
  1408 @ 2.75: 0.354 vs 0.335 ms).
* At low Eb/N0 its p99 is still worse than Gauss K16 on 1408 (2.73 vs 1.81 ms) and 256 (1.36 vs 0.74 ms), so the
  latency half of the gate fails too. Throughput at the low point is about half of Gauss K2 on 1408 (the
  attention call), equal to Gauss K16.

## Conclusion and what follows (as pre-registered)

Three learned per-bit proposal modules have now been tested against random copies in the same decoder with
paired tests on >= 300-error points: OffsetNet (Exp 24), NoiseNet (Exp 27) and the user's sparse GT (Exp 29, 30;
checkpoint and fine-tuned). None beats random copies. Per the rule fixed before this run, no more per-bit proposal
variants. The sparse GT's next role is a **per-frame decision** read off the stalled BP state (which frames will
fail / should get copies earlier / should be given up), where its global readout has a job random noise cannot do.
