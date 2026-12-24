# LatencyHybrid_BP experiment log (running notes)

| exp | what | kernel | status / headline |
|---|---|---|---|
| 1 | FER vs B=1 latency of BP variants; lh engine (CUDA graphs, per-block compaction) | gouravanirudh/lh-ldpc-exp1-t4 | done: same FER as BP(50) at 3.5x lower B=1 latency; learned NOMS / layered not faster (EXP1_SUMMARY.md) |
| 2 | learned prior offsets, messages kept (learned PriorTilt) | gouravanirudh/lh-ldpc-exp2-t4 | done: ~= BP at equal iterations; restart variant ~2x worse; pooling no effect (EXP2_SUMMARY.md) |
| 3 | K-parallel copies (copy 0 plain), best-of-K | gouravanirudh/lh-ldpc-exp3-t4 | done: ~0.55x FER on 704/256 at equal cap, none on 1408 (EXP3_SUMMARY.md) |
| 4 | deep MC confirmation, T0 10 vs 20, K 2 vs 4 | gouravanirudh/lh-ldpc-exp4-t4 | done: 0.67x/0.61x confirmed; T0=10 2x worse (EXP4_SUMMARY.md) |
| 5 | K=2-trained, overhead fix | gouravanirudh/lh-ldpc-exp5-t4 | done: B=1 = BP; gain only ~0.84x with K=2 training (EXP5_SUMMARY.md) |
| 6 | vs trained SGT (PyTorch engine), v1/v2, caps 50/200 | gourasri/lh-ldpc-exp6-t4 | done: beats SGT 5x10 on all codes; loses at cap 200 on 1408/256 (EXP6_SUMMARY.md) |
| 7 | fused Triton BP (2 kernels / iteration) | gouravanirudh/lh-ldpc-exp7-t4 | done: B=1 0.34-0.37 ms vs original 3.5-6.0 ms, same FER (EXP7_SUMMARY.md) |
| 8 | all on fused BP: BP vs SGT vs LH | gouravanirudh/lh-ldpc-exp8-t4 | done: LH beats SGT 5x10 everywhere; cap-200 issue; wrapper overhead (EXP8_SUMMARY.md) |
| 9 | exp8 + ml selection + perturbation window + v2 chunking | gourasri/lh-ldpc-exp9-t4 | done: beats SGT 5x10 (4.6-5.6x) and SGT 5x40 / BP(200) at cap 200 on all codes; cap 50 ~ SGT 5x40 (EXP9_SUMMARY.md) |
| 10 | final latency table, exp9 models loaded, lazy wrapper state | gourasri/lh-ldpc-exp10-t4 | done: LH median = fused BP; cap 200 1.9-2.7x below SGT 5x40; 13-18x faster than original SGT (EXP10_SUMMARY.md) |
| 11 | persistent Triton BP: one launch per decode, device-side early stop, flooding + layered | gouravanirudh/lh-ldpc-exp11-t4 | done: persistent layered 0.31 / 0.66 / 0.15 ms at B=1, half the FER of BP(50) at cap 50, 5-35x throughput (EXP11_SUMMARY.md) |
| 12 | LH retrained on row-layered SPA + persistent layered front (T0 10, Tr 3, caps 25/100) + num_warps 4/8/16 sweep | gouravanirudh/lh-ldpc-exp12-t4 | done: 16 warps -> persistent layered fastest BP (0.21/0.40/0.14 ms); LH-layered best FER, latency needs fast tail (EXP12_SUMMARY.md) |

| 13 | layered LH, 16-warp persistent front + one-launch layered tail (lh.persistent.LayeredFusedDecoder), exp12 models loaded, validation vs exp12 path | gouravanirudh/lh-ldpc-exp13-t4 | done: same decisions as exp12 path, 1.6-2.8x lower latency; best decoder on all codes (EXP13_SUMMARY.md) |
| 14 | lean layered LH: reused persistent buffers, kernel-side message zero-init (no memset), 1-byte convergence check; same-session vs exp13 path | gouravanirudh/lh-ldpc-exp14-t4 | done: LH cap 100 0.23 / 0.50 / 0.16 ms mean, 19-24x faster than original SGT 5x10 (EXP14_SUMMARY.md) |
| 15 | architecture for every frame: neural layered SPA (learned weight per iteration x base edge, in the persistent kernel) + layered LH retrained on it (lean path); same-session baselines: original BP(50), original SGT 5x10, SGT 5x10/5x40 on fused BP | gourasri/lh-ldpc-exp15-t4 | running |

Next candidates (code to write once 9/10/11 report):
* exp12: hybrid on the persistent kernel (persistent front-end for T0 - Tr iterations, state hand-off to KRunner)
  and, if layered wins, a module retrained on layered BP states;
* multi-codeword slots (many code blocks per launch) and an early-give-up classifier for p99 at low SNR.

## Exp 16 (2026-12-23, gouravanirudh/lh-ldpc-exp16-t4) -- DONE
Fixed-overhead breakdown + register-resident generated kernel (lh/regkernel.py RegBP) + CUDA-graph B = 1 launch.
Plain layered BP 0.083 / 0.226 / 0.049 ms (2x lower than exp14 at the same FER); LH v1 cap 100 with the graphed
RegBP front 0.128 / 0.355 / 0.084 ms mean at FER 4.0e-5 / 1.8e-4 / 1.4e-5 = 37x / 27x / 47x faster than the original
BP-SGT 5x10. Inline syndrome: slower, dropped. Summary: EXP16_SUMMARY.md.

## Exp 15 (2026-12-23, gourasri/lh-ldpc-exp15-t4) -- DONE, negative
Neural layered SPA (learned weight per iteration x base edge type, in the persistent kernel) + LH retrained on it.
Worse FER at cap 100 on every code (1.4-3.7x) and more iterations; dropped. Same-session original decoders:
BP(50) 4.39 / 6.62 / 3.43 ms, BP-SGT 5x10 4.91 / 9.63 / 3.91 ms. Summary: EXP15_SUMMARY.md.

## Exp 17 (2026-12-23, gouravanirudh/lh-ldpc-exp17-t4) -- DONE
Front-length sweep (7 / 12 / 17 / 27 plain iterations in the graphed RegBP front before the K-copy tail), no training.
Front 12: 1408 p99 1.51 -> 0.44 ms, mean 0.363 -> 0.281 ms at the same FER. New default. Best: 0.124 / 0.281 / 0.086 ms
mean, FER 4.4e-5 / 1.79e-4 / 1.4e-5 (39x / 34x / 46x faster than the original BP-SGT 5x10). Summary: EXP17_SUMMARY.md.

## Exp 18 (2026-12-23, gouravanirudh/lh-ldpc-exp18-t4) -- DONE
FER curves (5 points per code, >= 100 errors) + latency vs Eb/N0. LH has the lowest FER everywhere: 0.72-0.92x of
row-layered BP(200), 0.34-0.70x of BP-SGT 5x40. At/above the operating points +0.04-0.05 ms over layered BP(200);
at low Eb/N0 (FER >= 1e-2) its mean / p99 are 2-6x layered BP (host-driven tail runs to the cap). Summary: EXP18_SUMMARY.md.

## Exp 19 (2026-12-24, gouravanirudh/lh-ldpc-exp19-t4) -- DONE
Warm-started grouped tail (lh/regkernel.WarmTail): plain continuation of the K-copy tail in one launch, device-side stop.
Same FER; low-Eb/N0 mean -22 to -40 % (cap 100), cap 200 now about as fast as cap 100; op-point mean -3 to -9 %. p99 at
low Eb/N0 still dominated by the host-driven perturbation phase. Summary: EXP19_SUMMARY.md.

## Exp 20 (2026-12-24, gouravanirudh/lh-ldpc-exp20-t4 v3) -- DONE
Each tail block (Tr iterations + round statistics + stopping rule) in one register-resident launch (RoundKernel).
Correct (same frame errors), but only -3 to -12 % mean / -3 to -9 % p99 at low Eb/N0. Exp 21 profiles a tail frame.

## Exp 21 (2026-12-24, gouravanirudh/lh-ldpc-exp21-t4) -- DONE (profiling)
A tail frame costs ~3.5-4.8 ms: ~2 ms host-side PyTorch work (hand-off, expansion, checks, selection), ~0.55 ms per
module call in its graph, < 1.5 ms of BP iterations. Summary: EXP21_SUMMARY.md.

## Exp 22 (2026-12-24, gouravanirudh/lh-ldpc-exp22-t4) -- DONE
B = 1 path with every tail step in CUDA graphs (lh/fastb1.py FastHybridB1). Low-Eb/N0 p99 -23 to -51 % (704 3.0 dB:
5.0 -> 2.8 ms; 1408 2.5 dB now below layered BP(200)); op points unchanged (256: +0.015 ms, unresolved). torch.compile on
the module: no consistent gain. Device-side async stop -> ~5 % of tail frames decide differently run to run (same
algorithm). Summary: EXP22_SUMMARY.md.

## Exp 23 (2026-12-24, gouravanirudh/lh-ldpc-exp23-t4) -- DONE
Learned-round sweep (4 / 3 / 2 / 1) without retraining. 2 rounds = new default: FER 0.79-0.97x of layered BP(200), low-Eb/N0
p99 -30 to -35 % vs 4 rounds; op-point latency unchanged. Best decoder now: 0.113 / 0.259 / 0.076 ms mean at the op points.
Summary: EXP23_SUMMARY.md.


## Exp 24 / 24b (2026-12-24) -- DONE
Learned GNN vs untrained perturbations, same decoder and frames: noise-aided copies match or beat the GNN (704: 0.61-0.69x
vs 0.93-0.94x of BP(200)). Run with the copy-count bug (3 copies). Summary: EXP24_SUMMARY.md.

## Exp 25 (2026-12-24) -- DONE (bug found, fixed, re-run)
Diagnostics exposed the copy-count bug (below). Fixed re-run: 16 noise copies, perturbed for 2 rounds then cleared:
0.26-0.39x (704), 0.56-0.72x (1408), 0.55-0.64x (256) of layered BP(200) at +0.04 ms B = 1 mean; learned GNN (4 copies)
no better than 4 noise copies; keeping the noise for the whole tail is worse than BP. Summary: EXP25_SUMMARY.md.

### Copy-count bug and the claims it affects
`lh.engine.Runner.__init__` stored check_every in `self.K`, overwriting `KRunner.K` (set before `super().__init__`).
Every batched K-copy tail ran check_every copies: 5 in exp3-exp8 (Tr = 5), 3 from exp9 to the first exp25 run. The B = 1
graphed path (exp22-25) used the requested K; training (train_kway) used the requested K. Fixed in cb70486 (`Runner.blk`).
Claims that rest on 3- or 5-copy runs (re-read them in that light):
* exp3: "K = 4 / 8 / 16 identical, training concentrated the useful correction in one copy" -- all ran 5 copies; void.
* exp4: "2 and 4 copies identical" -- both ran 5 copies; void.
* exp9-exp23 hybrid FER (incl. "2.5x below BP-SGT 5x40", "best decoder 0.79-0.97x of BP(200)", "2 learned rounds as
  default", the exp10 README table): measured with 3 copies, while the exp22-23 B = 1 latency used 4 copies.
* exp24: "K = 16 no better than K = 4" -- both ran 3 copies; void.
* exp6-exp9 comparisons against BP-SGT used 5 / 3 copies; the BP-SGT rows themselves are unaffected.

## Exp 26 (2026-12-24, gourasri/lh-ldpc-exp26-t4) -- DONE
Noise-ensemble scaling: K = 16 / 32 / 64, sigma 0.3 / 0.45, plus K = 16 with 1 / 3 perturbation rounds.

K32 / K64: 0.33 / 0.30x (704 @ 3.25), 0.20 / 0.17x (704 @ 3.5), 0.65 / 0.60x and 0.46 / 0.39x (1408), 0.51 / 0.46x and
0.48 / 0.40x (256) of BP(200); B = 1 mean ~unchanged from K16; 1408 @ 2.75 dB p99 1.8 -> 2.9 ms at K64. sigma 0.45 ==
0.3; 1 / 3 rounds == 2. Summary: EXP26_SUMMARY.md.

## Exp 27 (2026-12-24, gouravanirudh/lh-ldpc-exp27-t4) -- DONE, negative
NoiseNet (learned per-bit noise scale / mean, one call per hard frame) vs Gaussian K16 / K4: equal FER and latency on
all codes; gate failed. Training unstable (704 scale to upper clamp, 1408 to lower clamp + bias, 256 ~0.4 sigma0), yet
all give the Gaussian FER: FER is insensitive to the perturbation (25x range of offset rms). Error classes: "no codeword"
is 78% / 96% / 72% of K16 errors, ML-certified 5% / 0.3% / 15%. B = 4096 throughput of K16: 0.51 / 0.87 / 0.52x of
BP(200). Summary: EXP27_SUMMARY.md.

## Exp 28 (2026-12-24, gouravanirudh/lh-ldpc-exp28-t4) -- DONE
Gaussian K = 16 sigma sweep (0 ... 3), K = 1 reference, one shared draw. sigma 0 == K = 1 exactly; sigma 0.001 already
gives 0.55-0.80x of BP(200) (diversity of trajectories), strength adds ~2x more on 704 only, flat from 0.3 to 3; one
shared draw loses almost all of the gain. Summary: EXP28_SUMMARY.md.

## Exp 29 (2026-12-24, gourasri/lh-ldpc-exp29-t4) -- DONE, negative
The user's trained sparse GT (BP-SGT checkpoints) as copy proposals in the ensemble: 1 SGT copy + 14 Gauss vs 16 Gauss;
copy 0 + SGT vs copy 0 + Gauss (K = 2); sparse Gauss on the 10% least confident bits (sigma 1 / 3). No training.
Result: 1 SGT copy + 14 Gauss == 16 Gauss; K = 2 SGT copy worse than a random copy on 704 (p < 0.01), slightly better
on 1408 / 256 (p 0.07-0.35); sparse noise == dense; SGT call: 1408 low-SNR p99 1.8 -> 7.4 ms, throughput halved.
Summary: EXP29_SUMMARY.md.

## Exp 30 (2026-12-24, gourasri/lh-ldpc-exp30-t4) -- PUSHED
Fine-tune the user's BP-SGT checkpoint as the single learned copy (K = 2: copy 0 plain + SGT copy) inside the exact
inference decoder (layered, state at 15 iterations, messages kept, 2 rounds of 3, offset cleared, cap ~100, ML
selection), 30 min per code, only on frames copy 0 fails at the cap; SGT selects 10% of bits (checkpoint parameters do
not depend on k). Rows: BP(200), K = 1, Gauss K = 2 [equal compute], SGT checkpoint K = 2, SGT fine-tuned K = 2,
Gauss K = 16 / 64 [equal B = 1 latency]; B = 4096 throughput at every Eb/N0 point.
Gate (fixed before the run): fine-tuned SGT K = 2 beats Gauss K = 2 on the same frames, exact McNemar p < 0.05, on at
least two codes, with B = 1 p99 no worse than Gauss K = 16. If it fails: no more per-bit proposal variants; the SGT's
remaining role is a per-frame decision (which frames need copies / early give-up).

* **Exp 30 DONE (gate FAILED).** Fine-tuned sparse GT as the K = 2 copy: never better than one Gauss copy (704
  significantly worse, p .006 / < .001; 1408, 256 tie). Training signal flat (copy-correct 0.7-1.8 % mean). The untuned checkpoint beat Gauss K2 at one
  point (256 @ 3.0, 26/46, p .024); fine-tuning removed it. Mean latency equal
  with k = 10 %, low-SNR p99 still worse than Gauss K16 on 1408 / 256. Per the pre-registered rule: no more per-bit
  proposal variants; next is a per-frame decision role. See EXP30_SUMMARY.md.

* **Exp 31 (pre-registered, written before any run): sparse GT as a per-frame give-up decision.** Decoder: the
  K = 16 Gauss-copy ensemble (front 12, cap 99). A frame unsolved after the front is scored; above a threshold the
  decoder gives up (front decision = sure frame error) instead of running the K-copy tail. Low Eb/N0 points where
  failures set the latency: 704 {2.75, 3.0}, 1408 {2.375, 2.5}, 256 {2.0, 2.25} dB. Scorers on the same frames:
  syndrome-weight rule (no training), MLP on 10 frame statistics, the user's SGT checkpoint (warm start, k = 10 %)
  with a mean / max pooled readout. Labels: K = 16 ensemble fails. Thresholds calibrated on a validation set (+2 / 5 /
  10 % FER), FER measured on a separate test set. References: plain layered BP through the same hook (K = 1, cap 201)
  with the rule, BP(200).
  **Gate:** on the test frames, with every scorer's threshold set to give exactly round(5 %) of the ensemble's errors
  as false give-ups, the SGT catches more ensemble failures than the rule AND than the MLP (exact McNemar on the
  caught sets, pooled over the two points of a code, p < 0.05), on >= 2 of 3 codes; and at the validation-calibrated
  5 % threshold the SGT gate's B = 1 p99 is no worse than 1.05 x the rule gate's and the MLP gate's on those codes.
  **Interpretation fixed in advance:** SGT > MLP and > rule -> a GNN-specific result. MLP ~ SGT (no significant
  difference), both > rule -> "a learned per-frame scheduler helps", not a GNN result. Rule ~ learned -> no value
  from learning; the give-up hook is a systems result only.

* **Exp 31 DONE (gate FAILED).** Matched (5 % false give-ups): MLP > SGT > rule on all codes (SGT vs MLP pooled
  153/366, 932/2404, 104/351, p < 1e-20; SGT vs rule SGT better, p <= 0.004). Give-up at a 2-10 % FER budget does not
  lower B = 1 latency (hook ~0.15 ms per tail frame; p99 up for every scorer). Exactness checks OK at all points.
  Outputs lost (written inside the deleted source folder; fixed). See EXP31_SUMMARY.md.
