# Project context: learned LDPC decoding (BP + GNN vs BP + sparse graph transformer)

Handoff document for a new Claude web project. State as of 2026-11-21. Everything here comes from the
repository, its result files, and the working conversations; "hypothesis" marks anything not tested.

## 1. Who and what

* User: Gourav Anirudh, working on an SRIP research project on machine-learning-aided LDPC decoding,
  with a mentor who reviews results. The user presents results as slides and short emails.
* Goal: compare belief-propagation (BP) decoding for LDPC codes with BP hybrids that put a learned module
  between BP runs, on regular, irregular and 5G NR LDPC codes, measuring error rate, latency, throughput,
  energy and memory.
* The two approaches compared:
  1. **BP + GNN**, adapted from NVIDIA's paper (Gong, Cammerer, Renes, "Graph Neural Networks for Enhanced
     Decoding of Quantum LDPC Codes", arXiv:2310.17758) to classical and 5G LDPC codes.
  2. **BP + sparse graph transformer (BP-SGT)**, our own: a transformer on the least-confident bits replaces
     the GNN. Plus an ablation, **BP-SGT-EEC**, using the attention of EfficientMPT (Park et al., ICLR 2026).

## 2. Working preferences (follow these)

* Slides and write-ups: technical and dense. All hyperparameters with the values tested, per-code results and
  the reason for each choice. No slogans, big-number tiles, icon cards, "how we stayed honest" slides.
* Training and heavy evaluation run on **Kaggle GPUs** (Tesla T4), never on the user's local CPU.
  Local runs are only seconds-long smoke tests.
* Do not overclaim. Separate measured facts from hypotheses. Label the BP-GNN baseline as an *adaptation of
  NVIDIA's idea*, not NVIDIA's implementation (see section 4).
* Statistical noise rule from the project (five repeat pairs): about 12 % on a mean over codes and about 25 %
  on a single code. At 100 frame errors a BLER point is about +-10 %; at 20 errors about +-22 %.
* When the user asks for something "to tell the mentor", draft it for that audience (short, spoken or email style).

## 3. Repository map (root: SRIP_LDPC_Decoding_using_Machine_Learning)

| Path | What it is | Status |
|---|---|---|
| `Nvidia_GNN+BP(lLatest)/` | PyTorch BP-GNN hybrid, our adaptation. `common/` (BP, GNN, training, eval, profiling), `normal_ldpc/`, `5g_ldpc/`, `final/` (run_final.py, code_bands.json, learned_configs.json), `kaggle/`, `results/final_comparison/` | **Authoritative** BP-GNN results |
| `SparseGT_BP/` | BP-SGT and EEC variants. Imports `common/` and the recipe from the BP-GNN project unchanged, so results merge. `sgt/`, `tuning/`, `final/` (sgt_config.json, sgt_eec_config.json, merge_sgt.py, profile_sgt.py), `ABLATION_EEC.md`, `results/final_comparison/COMPARISON.md` | **Authoritative** BP-SGT results |
| `Nvidia-Sionna method/` | NVIDIA's own released code for the *earlier* 2022 paper (Cammerer et al., "Graph Neural Networks for Channel Decoding", pure GNN, no BP stages), including a 5G BG2 notebook and Kaggle runs | Reference baseline, not the quantum paper |
| `Transformer Approaches/` | ECCT / AECCT (Choukroun and Wolf, arXiv:2203.14966) runs on LDPC (49,24) and CCSDS (128,64) | See section 9 |
| `codes/` | Validated larger LDPC matrices (n = 204 to 2048) with provenance (manifest.json, validate_codes.py) | Step 1 of the earlier "sparse GT" project |
| `sparse_gt/`, `BP+GNN /`, `GAT+BP`, `Results_GNN/`, `results/`, `Basic BP Decoder Implementation/` | Earlier attempts | **Abandoned / superseded.** The user said to ignore the old GAT+BP and BP+GNN corrector work |

Note: a folder `notes/` (slide deck, speaker notes) and `SparseGT_BP/presentation/` existed earlier in the
working tree but were not on disk on 2026-11-21 and `notes/` is now in `.gitignore`. Their contents are
summarised in section 10.

## 4. Methods

### 4.1 Shared decoding chain
`llr -> BP(T) -> refine -> BP(T) -> refine -> BP(T) -> refine -> BP(T) -> refine -> BP(T)`:
five BP runs and four refinement stages with **shared weights**. Sum-product BP, flooding schedule.
Budgets: **5x10** = 10 iterations per run (50 in total) and **5x40** (200 in total). The same trained weights
are used for both. Baselines: BP(50) and BP(200) iterations. Early stopping: a frame leaves the batch as soon
as its syndrome is satisfied, so the learned module only runs on frames BP failed. Optional OSD-2 post-processing.

### 4.2 BP-GNN (adapted from NVIDIA)
* Inputs: bits (6): channel LLR, prior, BP output, each as clip(x, +-20)/8 and tanh(x/2); checks (2): soft
  syndrome (product of tanh(L/2)) and 1 - 2*hard syndrome; edges (2): tanh(v2c/2), tanh(c2v/2).
* Embeddings: node state 16, edge state 8; added by node type (classical: degree; 5G: base-graph column,
  row, edge, independent of the lifting size Z).
* 2 message-passing layers (bit to check, check to bit), edge MLP hidden 48, mean aggregation, residual updates.
* Readout: new prior = clamp(channel LLR + learned correction, +-30), last layer zero-initialised so an untrained
  model equals BP with restarts.
* Parameters: 22,481 (MacKay 204), 25,377 (5G BG2), 26,649 (5G BG1). One stage costs 2.6 M to 45 M MACs.
* Loss: BCE after every GNN stage + 0.1 x soft-syndrome loss.

### 4.3 BP-SGT (ours)
After each BP run: select the k = 0.5 n least-confident bits (|LLR|); one token per bit from the stuck BP state
(|L|, s*llr, s*prior, unsatisfied-check fraction and count, fraction of check messages disagreeing with the hard
decision, mean s*tanh(c2v/2), syndrome weight, confidence rank, plus a VN-type embedding); 2 transformer layers,
width 64, 4 heads, feed-forward 128, **global attention with a learned bias from the Tanner graph** (number of
checks two selected bits share and how many are unsatisfied); correct the priors of those k bits as a residual on
the previous prior; restart BP. Zero-initialised head. 68k to 72k parameters. Loss: BCE after every stage + 0.1 x
soft-syndrome loss (same recipe as the GNN, `lam_syn=0.1` in `SparseGT_BP/sgt/specs.py`; deck slide 17 lists only
BCE, which understates it). The k x k x m shared-check term makes it expensive on long codes
(768 M MACs per stage on 5G n=1408 vs 45 M for the GNN).

### 4.4 BP-SGT-EEC (ablation)
Attention replaced by the EEC attention of EfficientMPT (official repo iil-postech/efficientmpt): no token-to-token
score matrix; each token receives a gated sum over its Tanner-graph neighbours; one global gate per head; cost
linear in tokens. Variants: EEC (every bit a token, k = n) and EEC50 (k = 0.5 n, selection kept). The paper's second
claim (a foundation model across codes) was not tested, and this is EEC *inside* our decoder, so the paper's own
numbers are not reproduced. **The full form of "EEC" is not stated anywhere in the repo; do not invent one.**

### 4.5 Tuning of BP-SGT (3 rounds, 20 to 30 minutes per config, three to five codes)
Factors tried: k_frac (0.05, 0.1, 0.15, 0.2, 0.3, 0.5), layers (2, 3), width (32, 64), attention (global + structure
bias, local), selection score (|L|, |L|/(1+unsat)), fix mode (residual, replace), base of next prior (previous
prior, channel LLR), lr (1e-3, 5e-4), heads (4, 8), structure bias on/off, hard fraction (0.75, 0.5), syndrome loss
(0.1, 0), BP between stages (restart, warm start). Findings: **k_frac dominates** (score 3.23 / 2.51 / 2.09 / 1.95 /
1.38 for 0.05 / 0.1 / 0.15 / 0.2 / 0.3; 0.5 best at 1.315); neighbour-only attention, 3 layers and no syndrome
loss are worse beyond noise; the Tanner bias effect is within noise; warm start reproduces BP(50) but learns
almost nothing. Winner (`SparseGT_BP/final/sgt_config.json`): restart BP every stage, k_frac 0.5, 2 layers,
d 64, 4 heads, global attention + bias, |L| selection, residual fix, hard fraction 0.75, lr 1e-3, 80 min plateau.

### 4.6 An attempt at an "exact NVIDIA port" (not usable)
A folder `Nvidia_FeedbackGNN_Exact_LDPC/` was built from NVIDIA's official TensorFlow repo
(github.com/gongaa/Feedback-GNN, Apache-2.0) converted to one classical H matrix (binary syndrome BP, one LLR per
bit, 1,861-parameter GNN; decoding the hard-decision error pattern from the syndrome, with prior |LLR|). It only
passed a 5-step smoke test, **was never trained, and the folder no longer exists on disk.** Known weaknesses of
that port: after the first BP run the GNN sees only posteriors and its output replaces the prior (channel
information per bit is lost), and its syndrome-only loss never penalises a wrong codeword that satisfies all checks.
Our BP-GNN's channel inputs and true-bit loss address both. It was never run on 5G BG2.

## 5. How the training data is created (important, often asked)

* **No stored dataset.** No collection of codes and no pre-made noisy frames. Each model is trained for **one fixed
  code** (one parity-check matrix). Every step simulates a fresh batch: random information bits -> encode ->
  BPSK -> AWGN at a random Eb/N0 **drawn per frame, uniformly, from a per-code range** -> channel LLRs (input);
  the transmitted codeword is the label. For 5G NR the first 2Z bits are punctured (LLR = 0).
* **One model per code, not per Eb/N0.** The model never receives Eb/N0 as an input, only LLRs. The same weights
  are evaluated at every Eb/N0 point to draw the BLER curves, and 5x10 / 5x40 use the same weights.
  (A teammate claimed one model per Eb/N0; that is wrong for the final results. No per-Eb/N0 models exist in the
  final BP-GNN or BP-SGT runs. A single model over a range may be slightly worse at one point than a specialist;
  not measured.)
* **Hard-example mining** (`common/train.py`): the training range is split into bands; frames that plain BP(10)
  fails on are collected into one pool per band; 75 % of each batch comes from the pools (drawn evenly across
  bands), 25 % are ordinary random frames. Reason: the learned module only acts on frames BP could not decode.
* **Validation:** model selection on a fixed seeded set of BP failures from the upper (harder) part of the range.
* **Evaluation:** fresh frames per Eb/N0 point until at least 100 frame errors (up to 0.5 to 3 M frames).
* **Training setup:** Adam lr 1e-3, batch 384 (96 on the 1408-bit code; smaller on long codes for BP-SGT),
  plateau LR halving, gradient clip 1.0, **80 min per code on a Tesla T4**.
* **Precedent:** ECCT (Choukroun and Wolf, "Error Correction Code Transformer", NeurIPS 2022, arXiv:2203.14966)
  also trains one code per model on freshly generated noise with Eb/N0 chosen at random from a range (2 to 7 dB in
  their code; they train on the all-zero codeword, we use random codewords). Source: `Transformer Approaches/ECCT/Main.py`.

Per-code training Eb/N0 range and validation point (`Nvidia_GNN+BP(lLatest)/final/code_bands.json`, dB):

| Code | Train range | Val point |
|---|---|---|
| MacKay (96,48) | 2.0 to 6.5 | 4.25 |
| MacKay (204,102) | 2.5 to 5.0 | 3.75 |
| MacKay (408,204) | 2.0 to 4.5 | 3.25 |
| CCSDS (128,64) | 2.5 to 6.0 | 4.25 |
| WiMAX (576,288) | 2.0 to 4.0 | 3.0 |
| 5G BG2 (128,64) | 2.0 to 5.5 | 3.75 |
| 5G BG2 (256,128) | 2.0 to 5.0 | 3.5 |
| 5G BG2 (512,256) | 2.0 to 4.0 | 3.0 |
| 5G BG1 (704,528) | 3.0 to 4.75 | 3.88 |
| 5G BG1 (1408,1056) | 3.0 to 4.0 | 3.5 |

## 6. Codes (10, all with BPSK/AWGN)

Regular MacKay (96,48), (204,102), (408,204) (bit degree 3, check degree 6); irregular CCSDS (128,64) (bit degrees
3 or 5, check degree 8), WiMAX 802.16e (576,288) (2, 3 or 6 / 6 or 7); 5G NR BG2 rate 1/2: (128,64), (256,128),
(512,256) and BG1 rate 3/4: (704,528), (1408,1056), lifted from base graphs of 3GPP TS 38.212 (tables from
NVIDIA Sionna, Apache-2.0; first 2Z bits punctured). MacKay codes: MacKay's Encyclopedia of Sparse Graph Codes;
CCSDS and WiMAX: the RPTU channel-codes database.

## 7. Results

### 7.1 Error rate (BLER at one Eb/N0 point per code; >= 100 errors for most entries, 20 minimum)

| Code | Eb/N0 | BP 50 | BP 200 | BP-GNN 5x10 | BP-SGT 5x10 | SGT-EEC 5x10 | BP-GNN 5x40 | BP-SGT 5x40 |
|---|---|---|---|---|---|---|---|---|
| MacKay (96,48) | 5 | 1.48e-4 | 7.10e-5 | 5.74e-5 | 5.24e-5 | 4.67e-5 | 3.90e-5 | 3.13e-5 |
| MacKay (204,102) | 4.5 | 6.06e-5 | 3.56e-5 | 1.33e-5 | 1.23e-5 | 1.63e-5 | 7.66e-6 | 6.99e-6 |
| MacKay (408,204) | 3 | 1.38e-3 | 7.40e-4 | 1.09e-3 | 1.54e-3 | 1.36e-3 | 6.16e-4 | 7.47e-4 |
| CCSDS (128,64) | 4.5 | 5.35e-4 | 1.98e-4 | 5.19e-4 | 3.44e-4 | 2.87e-4 | 2.00e-4 | 1.75e-4 |
| WiMAX (576,288) | 2.75 | 2.54e-4 | 1.14e-4 | 3.47e-4 | 6.38e-4 | 3.91e-4 | 8.07e-5 | 8.90e-5 |
| 5G BG2 (128,64) | 4 | 5.30e-4 | 1.81e-4 | 4.18e-4 | 5.30e-4 | 3.30e-4 | 1.85e-4 | 1.80e-4 |
| 5G BG2 (256,128) | 3 | 1.20e-3 | 5.43e-4 | 1.40e-3 | 1.51e-3 | 1.10e-3 | 4.79e-4 | 4.17e-4 |
| 5G BG2 (512,256) | 2 | 8.54e-3 | 5.42e-3 | 1.04e-2 | 1.38e-2 | 1.16e-2 | 4.80e-3 | 5.18e-3 |
| 5G BG1 (704,528) | 3.5 | 8.46e-4 | 4.88e-4 | 1.44e-3 | 1.80e-3 | 1.71e-3 | 5.03e-4 | 6.55e-4 |
| 5G BG1 (1408,1056) | 2.75 | 1.02e-2 | 5.62e-3 | 1.66e-2 | 2.24e-2 | 2.56e-2 | 6.16e-3 | 6.10e-3 |

Full table (with OSD-2 and EEC50) in `SparseGT_BP/results/final_comparison/COMPARISON.md`; BP-GNN-only table in
`Nvidia_GNN+BP(lLatest)/results/final_comparison/COMPARISON.md`.

### 7.2 Honest reading
* BP-SGT matches BP-GNN overall. Geometric-mean BLER ratio SGT/GNN over 20 points: **1.11 at 5x10** (SGT better at
  5 of 20) and **0.99 at 5x40** (better at 11 of 19); with OSD-2 1.05 and 0.98. SGT 5x40 vs BP(200): 0.76 (better
  at 14 of 20). SGT 5x10 vs BP(50): 0.98.
* **Clear SGT wins over the GNN:** CCSDS at 5x10 (3.4e-4 vs 5.2e-4; the EEC variant 2.9e-4 is 45 % lower; the GNN
  gives nothing over BP there); MacKay (96,48) at 5x40 (3.1e-5 vs 3.9e-5, 20 %); 5G BG2 (128,64) and (256,128) at
  5x10 with the EEC variant (3.3e-4 vs 4.2e-4; 1.1e-3 vs 1.4e-3). At 5x40 ours is lowest on 6 of 10 codes; at 5x10 one
  of our two variants is lowest on 5 of 10.
* **GNN better:** MacKay (408,204) at 5x10, WiMAX at both budgets, 5G (512,256) and (704,528) at 5x40, long 5G codes
  at 5x10. Hypothesis (partly supported): the transformer costs more per step, so on long codes it gets far fewer
  training steps in the same 80 min (e.g. 14.5k on MacKay 204 vs 2.6k on 5G 1408 and 3.3k on WiMAX).
* Most gaps between the learned methods are 10 to 20 %, about the noise level. Both learned methods at 5x10 on
  MacKay (96,48) and (204,102) are already below BP(200) (e.g. 1.2e-5 BP-SGT and 1.3e-5 BP-GNN vs 3.6e-5 BP(200) at
  4.5 dB), so that point is *not* a win over NVIDIA's approach.
* **Why it may work (hypotheses, not tested as mechanisms):** attention over all unreliable bits plus the shared
  unsatisfied checks lets the model see which unreliable bits belong to one stuck pattern; the GNN averages
  messages (diluting a wrong message on CCSDS's 8-bit checks). Supporting evidence from tuning: global attention
  with the graph bias beat local attention; the ResNet experiment (section 9) shows a corrector that ignores the
  graph gains almost nothing.

### 7.3 Cost (Tesla T4, early-stop decoding; rows come from separate Kaggle sessions, so differences under about 20 %
are not reliable; BP was not profiled for memory)

| MacKay (204,102), 3.0 dB | Latency 1 frame | Throughput (batch 4096) | Energy per codeword | Memory |
|---|---|---|---|---|
| BP 50 / BP 200 | 3.33 / 3.41 ms | 84.5k / 27.5k cw/s | 1467 / 4306 uJ | - |
| BP-GNN 5x10 / 5x40 | 2.65 / 3.64 ms | 50.4k / 22.2k | 2561 / 5132 uJ | 1749 MB |
| BP-SGT 5x10 / 5x40 | 2.50 / 3.14 ms | 56.1k / 24.1k | 2299 / 5080 uJ | 2972 MB |
| BP-SGT-EEC 5x10 | 2.68 ms | 56.1k | 2381 uJ | 2019 MB |

| 5G BG1 (1408,1056) | Latency | Throughput | Energy | Memory (batch 1024) |
|---|---|---|---|---|
| BP 50 / BP 200 | 5.20 / 5.13 ms | 17.1k / 15.6k | 4017 / 4034 uJ | - |
| BP-GNN 5x10 / 5x40 | 6.64 / 6.79 | 8.5k / 13.0k | 6927 / 4356 | 4088 MB |
| BP-SGT 5x10 / 5x40 | 5.49 / 6.36 | 3.0k / 13.0k | 23658 / 5049 | 2509 MB |
| BP-SGT-EEC 5x10 | 5.55 | 6.1k | 8226 | 1638 MB |

* Without early stopping BP-GNN 5x10 costs about 11x the energy of BP 50 (15826 uJ on MacKay 204; 142721 uJ on 5G 1408).
* EEC vs full SGT on the 1408-bit code: MACs per stage 768 M -> 91 M (8.5x fewer, GNN is 45 M); throughput vs BP 50
  0.21 -> 0.41; energy 5.2x -> 1.9x BP 50; memory 2.5 -> 1.6 GB (BP-GNN 4.1 GB). Among the three learned decoders EEC
  has the highest throughput on 6 of 10 codes, lowest energy on 6, lowest inference memory on 7.
* Profiling gotcha: two processes on a T4x2 session break NVML power readings (the index ignores
  CUDA_VISIBLE_DEVICES), so profile in a single process (`SparseGT_BP/final/profile_sgt.py`).
* Energy/throughput of the GNN on the long codes is worse than BP 50 (1.7x to 2.3x energy at 5x10).

### 7.4 EEC ablation (MacKay (204,102), BP-SGT vs EEC)
At equal k, EEC is about equal to the original (ratio 1.06); EEC with k = n is 0.86 at 5x10 and ties BP-GNN; the
energy penalty on long codes is gone. At 3.5 and 4.0 dB (about 100 errors each) 5x10: BP-SGT 1.28e-3 and 1.35e-4,
EEC 1.27e-3 and 1.36e-4. Where the full transformer was weakest at 5x10 (WiMAX, 5G), EEC is better: 5G (128,64) at
4.5 dB 3.6e-5 vs 6.8e-5; WiMAX at 3.0 dB 8.5e-5 vs 1.2e-4. Conclusion: the gain does not come from the k x k score
matrix; the cheaper variant is as good or better on most codes. Details in `SparseGT_BP/ABLATION_EEC.md`.

## 8. 5G BG2 specifics (asked about)
* BP-GNN (our adaptation) was run on BG2 (128,64), (256,128), (512,256) and BG1 (704,528), (1408,1056); it roughly
  matches BP at the same iteration count, no clear win (BG2 table: (128,64) 4 dB BP50 5.30e-4 / GNN 4.18e-4 /
  BP200 1.81e-4 / GNN 5x40 1.85e-4; (256,128) 3 dB 1.20e-3 / 1.40e-3 / 5.43e-4 / 4.79e-4; (512,256) 2 dB 8.54e-3 /
  1.04e-2 / 5.42e-3 / 4.80e-3).
* NVIDIA's 2022 GNN-only code (`Nvidia-Sionna method/`) trains on BG2 (n,k) = (140,60) ("using bg: bg2" in its log).
  NVIDIA's quantum paper never used 5G.

## 9. Other approaches tried
* **BP + ResNet corrector** on the LDPC (49,24) code from the ECCT database: BP(5) then a ResNet adds a zero-initialised
  LLR correction. At 4 dB BLER stays 4.4e-2 (same as BP(5)), BER 4.3e-3 (1D, 41.8k params) / 4.2e-3 (2D, 19.5k) vs 5.0e-3;
  plain BP(10) reaches 2.8e-2 BLER and is cheaper than the 2D ResNet (134 vs 148 us/frame). Different small code, so
  supporting evidence only.
* **ECCT / AECCT on CCSDS (128,64)** (Kaggle, 2026-11-05): both crashed with CUDA OOM at the first evaluation
  (test batch 2048 x 192 tokens). Checkpoints exist (ECCT 184 of 369 epochs, AECCT 214 epochs phase 1), **no BER/FER
  numbers exist**. To finish: eval-only kernel with `--test_batch_size 256`, then `plot_vs_transformers.py`; the
  checkpoints are under-trained versus the paper (about 1M updates). Do not claim a transformer-vs-hybrid result
  until that runs; ask before spending Kaggle quota.
* **Earlier "sparse GT" project (2026-10-29/30, superseded):** a graph transformer with k = 5 % of n: negative at
  equal GPU latency (BP(T+Delta) was 20 to 40x lower FER). Then learned min-sum decoders (spa/ms/nms/noms/wms,
  fp16, CUDA graphs): matched or beat SPA at the same T with 28 to 34 % less energy and 37 to 49 % more throughput
  on WiMAX, MacKay-1008 and ETH-2048; BP matched AFF3CT references within CI down to FER 1e-7; stuck frames have
  20 to 50 errors, so a corrector's niche is small at practical SNR.

## 10. Presentation and communication state
* Deck "BP + GNN (NVIDIA paper) and BP + Sparse Graph Transformer for LDPC decoding": 30 slides. 1 title; 2 datasets;
  3 Part 1 divider; 4 BP-GNN method; 5 GNN detail; 6 BP-GNN hyperparameters; 7 to 9 per-code curves (regular,
  irregular, 5G); 10 BLER table; 11 to 12 performance tables; 13 cost summary; 14 summary; 15 Part 2 divider; 16 BP-SGT
  method; 17 hyperparameters; 18 to 20 per-code curves; 21 BLER table; 22 EEC ablation; 23 to 25 SGT vs EEC; 26 to 27
  performance tables; 28 cost summary; 29 summary; 30 ResNet corrector. Built with pptxgenjs from `build_merged.js`
  (those files were in the missing `notes/deck/`). A BG2 BLER table was added to the BP-GNN 5G slide on 2026-11-06.
* Speaker notes for slides 18 to 30 were drafted (highlighting where BP-SGT is better, with honest "if asked" answers:
  the GNN is our adaptation, where the GNN wins, noise level, the SGT/GNN geometric-mean ratio). They lived in
  `notes/deck/speaker_notes_slides_18_30.md`, which is not on disk now.
* Wording issue to keep in mind: the deck's title and slide 3 call part 1 "(NVIDIA)", and earlier notes said "which I
  reproduced". Accurate wording: "adapted from NVIDIA's method".
* A short clarification email to the mentor on Eb/N0 training and data creation was drafted (content = section 5).
  Not sent by Claude.

## 11. Open items
1. Decide whether to build the exact NVIDIA port (one classical H, TensorFlow repo gongaa/Feedback-GNN) and train it
   on the same codes, including 5G BG2, for a like-for-like "NVIDIA's own recipe" baseline; or keep the adaptation and
   label it as such.
2. Finish the ECCT/AECCT CCSDS evaluation (section 9), or drop the transformer comparison.
3. If the mentor asks: measure a per-Eb/N0 specialist against the range-trained model; test outside the training range.
4. Recover or recreate the deck sources and speaker notes (not on disk).
5. EEC: confirm the expansion of the acronym from the paper (OpenReview PDF is behind a bot check; use the official repo).

## 12. Infrastructure notes
* Kaggle kernels are built by `build_kernel.py` in each project (`SparseGT_BP/kaggle/`, `Nvidia_GNN+BP(lLatest)/kaggle/`):
  the sources and code matrices are embedded as a base64 tarball in a single script. Sessions are T4 x2; run two queues
  in parallel with CUDA_VISIBLE_DEVICES. Limits seen: 2 concurrent batch GPU sessions per account; the CLI cannot cancel
  a running kernel and pushing a new version does not stop the old one; 30 GPU-hours per week per account.
* Local Python: the repo `.venv` is broken (built for Python 3.12; system is 3.14); a conda 3.12 environment was used
  instead. Smoke-test locally in seconds only.
* Scratch directories are wiped between sessions; keep anything durable inside the project.
* No credentials are included in this document on purpose.

## 13. Suggested files to attach to the new project's knowledge
`SparseGT_BP/README.md`, `SparseGT_BP/ABLATION_EEC.md`, `SparseGT_BP/results/final_comparison/COMPARISON.md`,
`Nvidia_GNN+BP(lLatest)/README.md`, `Nvidia_GNN+BP(lLatest)/results/final_comparison/COMPARISON.md`,
`Nvidia_GNN+BP(lLatest)/final/code_bands.json`, `Nvidia_GNN+BP(lLatest)/common/train.py`,
`SparseGT_BP/sgt/sgt_decoder.py`, `codes/README.md`, and this file.
