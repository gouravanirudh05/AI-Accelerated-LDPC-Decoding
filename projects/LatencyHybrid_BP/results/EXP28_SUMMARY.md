# Exp 28 -- noise-level sweep of the Gaussian copy ensemble (T4, gouravanirudh/lh-ldpc-exp28-t4, 2026-12-24)

No training. Same decoder as Exp 25-27 (front 12 + 3 plain layered iterations, 2 perturbation rounds of 3, then
offsets cleared, plain continuation to cap ~100, copy 0 plain, ML selection), K = 16, offset = sigma * rms(llr) * N(0,1)
per copy and bit. All rows on the same frames (batch 4096), >= 300 frame errors or 4.2M frames.

FER relative to layered BP(200) (frame errors in brackets in REPORT.md):

| row | 704 3.25 / 3.5 dB | 1408 2.75 / 3.0 dB | 256 2.5 / 3.0 dB |
|---|---|---|---|
| K = 1 (plain, same cap ~100) | 1.29 / 1.41 | 1.25 / 1.35 | 1.27 / 1.32 |
| sigma 0, K = 16 | 1.29 / 1.41 (identical to K = 1) | 1.25 / 1.35 (identical) | 1.27 / 1.32 (identical) |
| sigma 0.001 | 0.62 / 0.55 | 0.80 / 0.63 | 0.70 / 0.60 |
| sigma 0.01 | 0.58 / 0.56 | 0.74 / 0.61 | 0.67 / 0.62 |
| sigma 0.03 | 0.58 / 0.54 | 0.73 / 0.60 | 0.68 / 0.60 |
| sigma 0.1 | 0.52 / 0.46 | 0.68 / 0.57 | 0.68 / 0.57 |
| sigma 0.3 | 0.39 / 0.26 | 0.72 / 0.56 | 0.64 / 0.55 |
| sigma 1 | 0.40 / 0.27 | 0.74 / 0.53 | 0.67 / 0.59 |
| sigma 3 | 0.41 / 0.26 | 0.73 / 0.56 | 0.67 / 0.60 |
| sigma 0.3, one draw shared by all 15 perturbed copies | 0.89 / 0.81 | 1.10 / 1.04 | 1.07 / 0.98 |

Findings:
* Sanity: sigma = 0 with 16 copies gives exactly the K = 1 decoder (same error counts on the same frames), so the
  copies differ only through their offsets. (The ensemble's cap ~100 alone is 1.3-1.4x worse than BP(200).)
* Diversity, not strength, gives most of the gain. A perturbation of 0.001 x rms(llr) -- far below the channel noise --
  already gives 0.55-0.80x of BP(200): the hard frames sit on chaotic BP trajectories, and 15 slightly different starts
  explore 15 different trajectories.
* Strength adds a further ~2x on 704 (0.55 -> 0.26 from sigma 0.001 to 0.3) and little on 1408 / 256 (0.60-0.63 ->
  0.53-0.57); it is flat from 0.3 to 3.
* Identical copies (one shared draw) lose almost everything: the gain needs 15 different trajectories.
* B = 1 latency is the same for every sigma (it depends on K, not on the offsets).

Consequence for learned modules: a learned proposal competes with "15 diverse random trajectories", and its output
size barely matters. To help it must choose perturbations that fix errors better than random diverse ones (which
OffsetNet and NoiseNet did not), or decide where compute goes (which frames, how many copies). This explains Exp 27:
NoiseNet models with offset rms 0.12 to 3.0 all gave the Gaussian FER.
