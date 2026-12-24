# Exp 29 -- the trained sparse GT (BP-SGT checkpoints) as copy proposals (T4, gourasri/lh-ldpc-exp29-t4, 2026-12-24)

No training: the user's final BP-SGT checkpoints (SparseGT_BP, trained for the 5 x 10 restart schedule), called as
SparseGTBPDecoder.refine on the BP state of its copy (L, edge messages, prior = llr + offset) in the K-copy ensemble
(front 12 + 3 layered iterations, 2 perturbation rounds of 3, offsets cleared, cap ~100, copy 0 plain, ML selection).
Its new prior minus llr is the copy's offset. Same frames for every row, >= 300 errors or 4.2M frames.

FER relative to layered BP(200), and exact McNemar against the matching Gaussian row (frame errors only Gauss / only
SGT on the frames both decoded):

K = 1 (copy 0 only, same decoder and cap) is Exp 28's row: Exp 28 and 29 ran on the same frames (identical BP(200)
counts 305 / 225280, 310 / 73728, 302 / 86016).

| code, Eb/N0 | K1 (Exp 28) | Gauss K2 | copy 0 + SGT, K2 | paired K2 | Gauss K16 | 1 SGT + 14 Gauss, K16 | paired K16 | sparse Gauss 3, K16 |
|---|---|---|---|---|---|---|---|---|
| 704, 3.25 | 1.29 | 0.93 | 1.00 | 40 / 70, p 0.01 | 0.39 | 0.38 | 9 / 5, p 0.42 | 0.39 |
| 704, 3.5 | 1.41 | 0.79 | 1.02 | 35 / 113, p < 0.01 | 0.26 | 0.27 | 5 / 12, p 0.14 | 0.27 |
| 1408, 2.75 | 1.25 | 1.08 | 1.04 | 29 / 18, p 0.14 | 0.72 | 0.71 | 6 / 1, p 0.12 | 0.73 |
| 1408, 3.0 | 1.35 | 1.06 | 1.04 | 52 / 42, p 0.35 | 0.56 | 0.55 | 10 / 7, p 0.63 | 0.57 |
| 256, 2.5 | 1.27 | 1.03 | 0.99 | 46 / 33, p 0.18 | 0.64 | 0.64 | 9 / 6, p 0.61 | 0.66 |
| 256, 3.0 | 1.32 | 1.07 | 1.01 | 42 / 26, p 0.07 | 0.55 | 0.54 | 5 / 2, p 0.45 | 0.58 |

* A single SGT copy does real work: copy 0 + SGT is 0.71-0.82x of copy 0 alone on every code. It is weaker than a
  random copy on 704 (p < 0.01) and nominally better on 1408 and 256 (p 0.07-0.35 per point). That lean is a hypothesis,
  not a finding: 704 goes the other way, picking 1408 / 256 is post hoc, and OffsetNet at K = 4 showed the same shape
  (Exp 25) without holding up.
* One SGT copy among 15 changes nothing (the random copies already find what it finds).
* Sparse noise on the 10% least confident bits (the untrained top-k idea) == dense noise.

This is an out-of-distribution test of the checkpoints, not a verdict on the SGT: they were trained to replace the prior
of a restarted flooding BP (messages zeroed) at iteration 10; here they read a layered state at iteration 15 with
messages kept, and their output is applied for 2 rounds (accumulating), then cleared.

Cost: the SGT call (attention over its selected bits on every hard frame) raises low-Eb/N0 p99 from 1.8 to 7.4 ms on
1408 @ 2.75 dB and 0.75 -> 1.85 ms on 256 @ 2.5 dB, and halves B = 4096 throughput (704: 400k -> 191k cw/s; 1408:
108k -> 51k; 256: 491k -> 321k). B = 1 mean near the operating points: +0.005 / +0.015 / 0 ms.

Conclusion: the checkpoints, used out of distribution, do not beat random proposals. K = 2 -- where a single proposal
has to be good rather than diverse -- is where training the SGT inside this decoder (Exp 30) has the best chance.
