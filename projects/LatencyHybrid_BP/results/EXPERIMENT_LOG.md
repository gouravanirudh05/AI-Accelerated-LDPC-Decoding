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
| 9 | exp8 + ml selection + perturbation window + v2 chunking | gourasri/lh-ldpc-exp9-t4 | running |
| 10 | final latency table, exp9 models loaded, lazy wrapper state | (to push after exp9, gourasri) | built + smoke-tested |
| 11 | persistent Triton BP: one launch per decode, device-side early stop, flooding + layered | gouravanirudh/lh-ldpc-exp11-t4 | running |
| 12 | LH on the persistent kernel (PersistentHybrid; exp8_final.py --front persistent / persistent-layered, exp9 models loaded, --no-sgt) | (after exp9 + exp11) | code written |

Next candidates (code to write once 9/10/11 report):
* exp12: hybrid on the persistent kernel (persistent front-end for T0 - Tr iterations, state hand-off to KRunner)
  and, if layered wins, a module retrained on layered BP states;
* multi-codeword slots (many code blocks per launch) and an early-give-up classifier for p99 at low SNR.
