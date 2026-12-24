# Experiment 31: the sparse GT as a per-frame give-up decision: gate FAILED

T4, one session, `gourasri/lh-ldpc-exp31-t4`. Decoder: the K = 16 Gauss-copy ensemble (front 12, cap 99). A frame
unsolved after the 12-iteration front is scored; above a threshold the decoder returns the front decision (a sure frame
error) instead of running the K-copy tail. Points at 1-10 % FER: 704 {2.75, 3.0}, 1408 {2.375, 2.5}, 256 {2.0, 2.25} dB.
Scorers on the same frames: syndrome-weight rule (no training), MLP on 10 frame statistics (2 min), the user's SGT
checkpoint (warm start, k = 10 %, mean / max pooled readout, 20 min). Labels: the 16-copy ensemble still fails.
Thresholds calibrated on a validation set; FER on a separate test set (131k-311k frames, >= 1500 ensemble errors).
Raw numbers: `exp31_t4/log.txt` (the JSON / report / models were written inside the kernel's source folder, which the
kernel deletes at the end; fixed for future runs: outputs now go to /kaggle/working/results/exp31).

## Correctness

* Gated plain BP (K = 1, rule) errors == offline bookkeeping at all 6 points (360/360, 69/69, 930/930, 381/381,
  256/256, 97/97).
* B = 1 give-ups measured == predicted from the front states, every configuration.
* No CUDA-graph capture failure (the SGT scorer ran inside a graph).

## Gate: matched comparison (each scorer's threshold gives exactly round(5 %) of ensemble errors as false give-ups)

Tail failures caught, and exact McNemar on the caught sets:

| point | tail failures | rule | MLP | SGT | SGT vs rule | SGT vs MLP | MLP vs rule |
|---|---|---|---|---|---|---|---|
| 704 @ 2.75 | 3801 | 127 | 374 | 184 | 183/126 | 135/325 | 355/108 |
| 704 @ 3.0 | 1490 | 25 | 46 | 23 | 22/24 | 18/41 | 43/22 |
| 1408 @ 2.375 | 11858 | 1049 | 2411 | 1268 | 1109/890 | 728/1871 | 2106/744 |
| 1408 @ 2.5 | 4707 | 248 | 642 | 313 | 291/226 | 204/533 | 623/229 |
| 256 @ 2.0 | 2812 | 72 | 300 | 119 | 118/71 | 75/256 | 295/67 |
| 256 @ 2.25 | 1472 | 18 | 110 | 44 | 44/18 | 29/95 | 109/17 |

Pooled per code (only-A / only-B, p): SGT vs rule 205/150 (p 0.004), 1400/1116 (p 2e-8), 162/89 (p 5e-6): SGT better.
SGT vs MLP 153/366 (p 4e-21), 932/2404 (p 5e-148), 104/351 (p 2e-32): **SGT much worse**. MLP vs rule: 398/130,
2729/973, 404/84 (all p < 1e-30). Test AUC (ensemble labels): rule 0.60-0.79, MLP 0.70-0.83, SGT 0.61-0.76.

**Gate failed on all three codes** (SGT must beat the rule AND the MLP). The order is MLP > SGT > rule. Under the
interpretation fixed before the run, this is neither the GNN outcome nor "MLP ~ SGT": a small learned scheduler on frame
statistics classifies doomed frames far better than the rule, and the sparse GT adds nothing over it.

## Latency: the give-up hook does not pay at a 2-10 % FER budget

B = 1 mean / p99 ms, validation-calibrated 5 % threshold (the 10 % threshold is similar):

| point | BP(200) | ensemble, no give-up | + rule | + MLP | + SGT |
|---|---|---|---|---|---|
| 704 @ 2.75 | 0.250 / 2.92 | 0.244 / 2.02 | 0.257 / 2.17 | 0.255 / 2.19 | 0.306 / 2.67 |
| 704 @ 3.0 | 0.131 / 1.01 | 0.160 / 1.00 | 0.165 / 1.14 | 0.165 / 1.17 | 0.180 / 1.63 |
| 1408 @ 2.375 | 1.106 / 7.03 | 0.879 / 4.38 | 0.887 / 4.58 | 0.847 / 4.59 | 1.025 / 5.09 |
| 1408 @ 2.5 | 0.608 / 6.99 | 0.554 / 4.37 | 0.572 / 4.56 | 0.556 / 4.58 | 0.639 / 5.07 |
| 256 @ 2.0 | 0.110 / 1.49 | 0.145 / 1.31 | 0.154 / 1.46 | 0.156 / 1.48 | 0.178 / 1.78 |
| 256 @ 2.25 | 0.078 / 1.48 | 0.112 / 0.74 | 0.119 / 0.89 | 0.124 / 0.97 | 0.126 / 1.24 |

* At the budgets tested, only 1-20 % of doomed frames are caught (AUC 0.60-0.83: after 12 iterations doomed and
  recoverable frames look alike), so few slow frames are removed.
* The hook itself costs ~0.15 ms on every frame that reaches the tail (statistics + one more graph replay and 1-byte
  read); the SGT scorer costs more. Net: p99 rises with every scorer at every point; mean falls only for the MLP on
  1408 (0.879 -> 0.847 ms at 5 %, 0.816 ms at 10 %).
* Why p99 could not drop at all: p99 falls only if the doomed frames still running to the cap fall below 1 % of all
  frames, i.e. recall > 1 - 1 % / (doomed share). Doomed share of frames: 1408 @ 2.375 9.0 % (needs ~89 % recall),
  1408 @ 2.5 3.6 % (~72 %), 704 @ 2.75 2.9 % (~66 %), 256 @ 2.0 2.1 % (~53 %); at 704 @ 3.0 (0.5 %) and 256 @ 2.25
  (0.7 %) doomed frames never set p99. Recall at the 5 % budget was 1-20 %, so the p99 half of the gate was out of reach
  for any scorer at this decision point. A revisit should be scored on mean latency or tail compute, or at FER ~ 1 %,
  against a plain-BP cap sweep.
* Side finding: at these low Eb/N0 the 16-copy ensemble (cap 99) has lower FER than BP(200) (e.g. 1408 @ 2.375:
  11860 vs 13717 errors) and lower p99 on 704 @ 2.75, both 1408 points and both 256 points (1408 @ 2.375: 4.38 vs
  7.03 ms) -- largely because its cap is 99 vs 200; BP at a cap of 99 was not timed in this run.

## SGT training caveat

The SGT readout's validation AUC peaked and then drifted down (704: max 0.769, final 0.673; 1408: 0.870 -> 0.805;
256: 0.728 -> 0.631); there was no best-checkpoint selection. Even its peak (an optimistic max over many evaluations)
only matched the MLP's final AUC (0.768 / 0.872 / 0.736), so checkpoint selection would likely give "SGT ~ MLP", still
not a GNN-specific gain.

## Conclusion

* GNN question: the sparse GT's pooled readout does not beat a 4.9k-parameter MLP on 10 frame statistics at deciding
  which frames to abandon (gate failed, pre-registered). A learned scheduler helps classification; the GNN does not.
* Latency question: abandoning frames at iteration 12 with a <= 10 % FER cost does not lower B = 1 latency here; the
  hook's overhead outweighs the few slow frames it removes.
* Possible follow-ups (not run): decide after the noisy rounds (iteration ~21, more informative state); fold the
  rule / MLP into the existing round graph so the hook costs no extra replay; compare against BP at an equal cap of 99.
