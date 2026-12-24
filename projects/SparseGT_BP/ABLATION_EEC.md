# Ablation: EEC attention (EfficientMPT) inside BP-SGT

Question: what happens if the k x k attention of the BP-SGT decoder is replaced by
the EEC attention of *Efficient Message-Passing Transformer for Error Correcting
Codes* (Park et al., ICLR 2026)?

## What EEC attention is

From the authors' code (`Model.py`, github.com/iil-postech/efficientmpt, commit 11524f1):

```
gate  = softmax( mean_i(W1 x_i) / N )        one vector per head, softmax over its channels
out_j = W3 ( gate * sum_{i in N(j)} W2 x_i ) neighbours N(j) given by the parity-check matrix
```

N is the number of receiving tokens. There is no token-to-token score matrix: every
token receives the sum over its Tanner-graph neighbours, scaled by one gate shared
by all tokens of the frame. Layers alternate bit <- check and check <- bit updates
with shared weights, and the output adds the summed check embeddings to the bit
embeddings.

This targets the weak point of BP-SGT. With k = 50 % of n, the k x k attention and
above all the shared-check counts (k x k x m) cost 768 M multiply-adds per stage on
5G n=1408, against 45 M for the BP-GNN.

It also changes what the module is: with no token-to-token scores, EEC is close to
a small message-passing GNN on the selected subgraph plus a global channel gate.
The ablation therefore also asks whether the k x k attention was earning its cost.

## Assumptions

Scope:

1. **"The idea" means EEC attention**, the paper's central mechanism. Its second claim,
   a foundation model fine-tuned across codes, is not tested.
2. **EEC goes inside the existing decoder**: it replaces the attention between the
   BP runs and acts on the top-k bits. EfficientMPT itself is a standalone decoder over
   all bits, so this does not reproduce the paper's numbers, and its reported
   memory / FLOPs savings (against ECCT) do not carry over.

Source of the method:

3. **The official code is the reference, not the paper text.** The PDF could not be
   read: OpenReview's bot check blocked automated access, so only the abstract was
   available. If the paper describes something the code does not do, this follows the
   code.
4. **Naming.** The abstract speaks of query and key with no value; the code calls the
   same two projections key and value. They are assumed to be the same thing.

Design choices that the paper does not settle for this setting:

5. **The pairwise bias is dropped**, because EEC has no k x k map to add it to. The
   Tanner graph enters through neighbour sums restricted to the selected bits.
6. **Check tokens** (`eec_cross`): all m checks, as in the official code, including
   checks touching no selected bit. Features: hard syndrome, soft syndrome, frame
   syndrome weight, plus a check-type embedding. The official code uses the syndrome
   only; the extra features match what the bit tokens already receive.
7. **Two variants.** `eec_cross` is EfficientMPT's layer and the primary arm. `eec` keeps
   bit tokens only (two hops through the checks per layer) as the smallest possible
   swap, and loses per-check syndrome information.

Deliberate differences from the official code:

8. **LayerNorm on the source tokens.** In the official layer the normalised input is
   discarded, so attention reads unnormalised tokens, which looks unintended. Here the
   source tokens are normalised.
9. **Sparse edge sums** replace the dense product with H. Same result (checked in
   `tests/test_eec.py`), far fewer operations.
10. **Size and optimiser stay those of BP-SGT**: 2 layers, d 64, 4 heads, FF 2d, lr 1e-3
    plateau. The official defaults are 6 layers, 8 heads, FF 4d, lr 1e-4 cosine. Keeping
    BP-SGT's values isolates the attention; arms `ab_x_L4` and `ab_x_lr` probe depth and
    learning rate.
11. **The temperature N is kept by default**, although with hundreds of tokens it makes the
    gate almost uniform. Arms `ab_x_sqrt` and `ab_x_nogate` test whether this matters.

Comparison protocol:

12. **Same training budget in wall-clock time** (30 min screening, 80 min final), same
    recipe, same frames. A faster model gets more steps in the budget; steps are reported.
13. **Same batch size as the original**, including batch 32 on 5G n=1408, even though EEC
    could use a larger one. A larger batch would favour EEC for a reason other than the
    attention. `ab_x_k100` is the exception as it has no k = 100 % original to match.
14. **Noise.** Five repeat pairs differ by 5-7 % on the mean and up to 26 % on one code, so
    changes under about 12 % on the mean and 25 % on one code are treated as no difference
    (2 x RMS of the repeats). The seed-0 original is `r3_k50` of round 3.
15. **Tuning effort is unequal.** The original went through three rounds; EEC gets one round
    of ten arms, on four of the ten codes. This favours the original.

## Stage 1: screening

MacKay (204,102), WiMAX (576,288), 5G BG2 (128,64), 5G BG1 (704,528); 30 min per arm,
k = 50 % unless stated. Score = mean BLER / BLER(BP(50)) at three high-SNR points on the
same seeded frames, combined over codes by geometric mean.

| arm | change from the original |
|---|---|
| `ab_orig_s1` | none: original attention, seed 1 |
| `ab_vn` | EEC, bit tokens only |
| `ab_x` | EEC, EfficientMPT layer (primary) |
| `ab_x_s1` | same, seed 1 |
| `ab_x_sqrt` | gate temperature sqrt(head dim) |
| `ab_x_nogate` | no global gate |
| `ab_x_k30`, `ab_x_k100` | k = 30 %, k = 100 % |
| `ab_x_L4` | 4 layers |
| `ab_x_lr` | lr 5e-4 |

Second batch, **added after seeing the first results** (`tuning/ablation_eec2.json`):

| arm | why |
|---|---|
| `ab_vn_k100` | the missing cell: bit tokens only at k = 100 % |
| `ab_vn_s1`, `ab_x_k100_s1` | second seeds of the two leading arms, so one lucky run cannot decide |
| `ab_orig_s1`, `ab_vn`, `ab_x_L4` on WiMAX | rerun: that queue ran out of T4 memory in `ab_x_L4` before evaluation. `ab_x_L4` uses batch 192 there, the one arm that departs from assumption 13 |

## Stage 2: final comparison

Rule fixed before the results: the EEC arm with the lowest overall score goes to the final
protocol on all 10 codes, whether or not it beats the original: 80 min training, deep
Monte Carlo, 5x10 and 5x40, with and without OSD-2, then a single-process profile. Added
with the second batch, before its results: an arm with two seeds is scored by the geometric
mean of both.

Applying the rule (results/ablation_eec/SCREENING.md): `ab_vn_k100` wins with 0.99 overall, against
1.17 for the original. It goes to the final as **SGT-EEC**. Three cautions:

* At k = 100 % every bit is a token, so this arm no longer selects the top-k bits.
* It has one seed and was added after the first results.
* It trained about twice as many steps on the long codes in the same 30 minutes.

**SGT-EEC50** (`ab_vn`, k = 50 %) also goes to the final. This goes beyond the rule, because the
winner has no selection left: it is the best EEC arm that keeps top-k (1.24, two seeds).

## Results

Full tables: results/ablation_eec/SCREENING.md and results/ablation_eec/FINAL.md.

BLER ratio on all 10 codes, 80 min training, one run per code; below 1 means fewer frame errors.
Mean over codes, 95 % interval in brackets.

| comparison | 5x10 | 5x40 | 5x10 + OSD-2 | 5x40 + OSD-2 |
|---|---|---|---|---|
| SGT-EEC50 vs original (equal k) | 1.07 (0.84-1.36) | 1.06 (0.92-1.23) | 1.08 (0.79-1.47) | 1.02 (0.91-1.15) |
| SGT-EEC vs original | 0.86 (0.72-1.04) | 1.01 (0.92-1.12) | 0.81 (0.68-0.97) | 0.83 (0.70-1.00) |
| SGT-EEC vs BP-GNN | 0.96 (0.76-1.21) | 0.98 (0.87-1.10) | 0.85 (0.69-1.04) | 0.81 (0.61-1.07) |
| SGT-EEC50 vs BP-GNN | 1.18 (1.06-1.32) | 1.09 (0.98-1.20) | 1.13 (0.99-1.28) | 0.99 (0.82-1.20) |

Energy per codeword relative to BP(50) of the same session, 5x10, single-process profile:

| code | BP-GNN | original | SGT-EEC | SGT-EEC50 |
|---|---|---|---|---|
| 5G (512,256) | 2.25 | 3.70 | 2.10 | 1.77 |
| WiMAX (576,288) | 1.07 | 1.88 | 1.42 | 1.36 |
| 5G (1408,1056) | 1.72 | 5.20 | 1.86 | 1.78 |
| mean of all 10 codes | 1.67 | 2.02 | 1.61 | 1.50 |

Conclusions:

* **At equal k, EEC is no better than k x k attention**: about 6 % worse, within noise. It
  preserves accuracy, as the paper claims, and does not improve it.
* **SGT-EEC's gain at 5x10 appears to come from k = 100 %** (0.81 against EEC at k = 50 %, interval
  0.62-1.05), which the original cannot afford. At 5x40 the gain disappears. One interval of the
  table excludes 1, and with this many comparisons that alone is not strong evidence.
* **SGT-EEC ties BP-GNN.** With no selection left and a gate that adds nothing, it is close to a
  simple GNN over all bits.
* **The global gate and the check tokens add nothing measurable** in this setting.
* **EEC removes the energy penalty on long codes.** On 5G (1408,1056), 17 times fewer multiply-adds
  at k = 50 % gave 2.9 times less energy; most of the time is BP itself. On short codes the
  check-token variant costs more multiply-adds than the original.
* **Selection costs accuracy.** More bits helped at every step, so top-k is a compute knob. SGT-EEC50
  is the version that keeps it: original accuracy at BP-GNN cost, but 18 % worse than BP-GNN at 5x10.
