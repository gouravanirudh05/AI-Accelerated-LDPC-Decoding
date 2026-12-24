# Lowering GPU latency of BP + learned-module LDPC decoders: survey and research plan

Written 2026-12-21. (Paths below are relative to `projects/`; implementation and results of the plan:
`projects/LatencyHybrid_BP/`.) Scope: the `BP -> module -> BP` family in this repository (BP-GNN, BP-SGT,
BP-PGNN, BP-DAT) on 5G NR and classical LDPC codes, measured on a Tesla T4. The goal is
**lower decoding latency on a GPU at equal or better frame error rate**, not lower BLER at an
equal BP iteration count. `DualAttention_BP/RESEARCH.md` already surveys general GNN
architectures (bipartite transformers, non-backtracking MP, hypergraph, sheaf, Co-GNN, Graph
Mamba). This document does not repeat that survey. It covers the decoding literature, the
GPU-systems literature, and the GNN efficiency tricks, and it turns them into experiments.

How to read the sources: papers marked **[full text]** were read in their body text for this
survey. Papers marked **[abstract]** are summarised from the abstract only. Several sources are
arXiv preprints from late 2026 (IDs 26xx.xxxxx) and have not been peer reviewed.

---

## 1. What our own results already say

These five facts decide where latency can be won. They come from files in this repository.

### F1. Mean latency is set by the first BP run, not by the module

From `SparseGT_BP/schedule_study/results/combined/task2_stopping_points/task1/STOPPING.md`,
5G BG1 (1408,1056), BP-SGT 5x10:

| Eb/N0 | frames stopping in BP run 1 | mean SGT calls per frame |
|---|---|---|
| 3.0 dB | 72.3 % | 0.312 |
| 3.25 dB | 91.7 % | 0.087 |
| 3.5 dB | 98.3 % | 0.017 |

From `FastDAT_BP/results/kaggle_fastdat_t4/results/fastdat_t4/REPORT.md` (one T4 session, 5G
1408 at 3.25 dB, B = 1, early stopping included):

| decoder | B=1 mean | B=1 p95 |
|---|---|---|
| BP(50), original | 5.73 ms | 7.96 ms |
| BP(50), fast engine | 1.66 ms | 2.19 ms |
| BP-SGT, fast engine | 2.01 ms | 5.90 ms |
| BP-DAT fp32, fast engine | 1.82 ms | 4.09 ms |

A faster module mostly improves **p95 latency and low-SNR throughput**. It barely moves the
mean at the operating point, because more than 90 % of frames never reach it. Any plan that
promises a large mean-latency cut from a better GNN alone is over-promising.

### F2. Restarting BP every 10 iterations is what breaks the long codes

From `task1_bp_schedules/SCHEDULES.md` and `task5_single_vs_interleaved/SINGLE_VS_INTERLEAVED.md`
(geometric-mean BLER ratio against BP with the same total iterations; > 1 means worse):

| code | SGT 5x10 | SGT 5x5 | SGT single-stage 2x25 | SGT 5x40 (vs BP(200)) |
|---|---|---|---|---|
| 5G BG1 (1408,1056) | 3.24 | 137.7 | 1.19 | 0.99 |
| 5G BG1 (704,528) | 1.54 | 25.2 | - | 1.07 |
| 5G BG2 (512,256) | 2.09 | 25.3 | 1.04 | 1.16 |
| MacKay (204,102) | 0.53 | 1.28 | 0.72 | 0.49 |

BP(10) alone has BLER 0.28 at 3.0 dB on 5G 1408. Most frames need more than 10 iterations, so a
restart at iteration 10 throws away nearly-converged frames. Changing the module did not fix
this. PGNN with protograph pooling is 1.55x BP(50) on the n >= 512 codes
(`PooledGNN_BP/results/final_comparison/COMPARISON.md`), and at 3.25 dB on 5G 1408 every hybrid
at 5x10 has a higher FER than BP(50): BP 9.77e-5, BP-GNN 1.71e-4, BP-DAT 2.69e-4, BP-SGT
3.42e-4 (FastDAT report). **The schedule and message retention are bigger levers than the next
module architecture.**

### F3. Engineering gave the largest measured gain so far, at the cost of throughput

* BP(50) at B = 1 costs 21-24 ms eager and 3.2-3.5 ms as a CUDA graph on every code from
  n = 96 to n = 1536. About 85 % of eager time is launch overhead, and one SPA iteration issues
  about 31 torch ops (`Latency_Analysis/README.md`).
* The FastDAT engine (masked early stop, block-wise CUDA graphs, padded gather tables) cut the
  B = 1 mean on 5G 1408 from 5.73 to 1.66 ms (3.5x).
* It also cut large-batch throughput: BP(50) at B = 1024 drops from 27,445 to 7,416 cw/s on
  5G 704 and from 15,636 to 4,622 cw/s on 5G 1408. Converged frames keep computing until the next
  stage boundary. The zero-sync "fixed" rows are slower than the original even at B = 1
  (5.96 vs 5.05 ms on 704), because they always run every iteration.

### F4. Break-even cost of a module call

Graphed BP at B = 1 costs about 0.07 ms per iteration (3.50 ms / 50 on 5G 1408). One graphed SGT
stage costs 3.17 ms on 5G 1408 and 1.25 ms on 5G 704 (`Latency_Analysis/README.md`; these rows
come from different Kaggle sessions, so differences under about 20 % are not reliable). One SGT
call is therefore worth about **45 BP iterations on 1408 and about 18 on 704**. A module pays for
itself in latency only if each call saves more BP iterations than that, or turns a failure into a
success that would otherwise cost a retransmission. The step-3 result from 2026-10-29 said the
same: the GT pipeline cost about 10 BP iterations of latency for a gain worth fewer than 5.

### F5. Learned BP itself is a proven win

Step 4 (`sparse_gt/mp_decoder.py`, `results/kaggle_step4_*`): learned normalized/offset min-sum
in fp16 with CUDA graphs matched or beat SPA(T) at the same T, with 28-34 % less energy and
37-49 % more throughput on WiMAX, MacKay 1008 and ETH 2048. At high SNR on ETH 2048, NOMS(10)
matched SPA(20) (-64 % energy) and NOMS(20) matched SPA(50) (-71 %). This came from a cheaper
and faster-converging iteration, with no module between runs.

### Evaluation rule for everything below

1. Compare decoders **at equal measured T4 latency**, never at equal BP iteration count. The
   main plot is FER against latency (B = 1 mean, B = 1 p95) on 5G 704 and 5G 1408, where the
   hybrids currently lose, plus MacKay 204 and CCSDS, where they currently win.
2. Every row reports **B = 1 mean, B = 1 p95, throughput at B = 1024, FER at two Eb/N0 points,
   mean BP iterations and mean module calls**, measured in **one process on one GPU in one
   session**. NVML ignores `CUDA_VISIBLE_DEVICES`, so energy rows need a single process per
   session.
3. Noise rule from the five repeat pairs: 12 % on the mean over codes, 25 % on one code.

---

## 2. Literature survey, grouped by the lever each paper pulls

### 2.1 A learned module between BP runs (our family)

| work | what it does | relevance to latency |
|---|---|---|
| Cammerer, Hoydis, Aït Aoudia, Keller, *Graph Neural Networks for Channel Decoding*, 2022, arXiv 2207.14742 [abstract] | Full GNN message passing replaces BP. Beats weighted BP on BCH (63,45) by 0.4 dB with fewer iterations. On 5G NR LDPC it is only "competitive" with BP | The origin of our BP-GNN baseline. On 5G it brings no gain over BP |
| Gong, Cammerer, Renes, *GNNs for Enhanced Decoding of Quantum LDPC Codes*, arXiv 2310.17758 [full text] | Feedback GNN between BP runs. It maps the previous run's posteriors to a refined prior for the next run. **Schedule (64,16,16,16): one long first run, then short runs after each GNN call**. Training: (1) collect BP(64) failures, (2) train a coarse GNN between two 16-iteration runs, (3) use it to mine hard examples, (4) fine-tune on a 50/50 easy/hard mix; 10 seeds, best kept. The authors note one GNN call costs about as much as 16 BP iterations | Our pipeline, with the schedule we lack: the first run is long enough that most frames converge before any restart. Three short attempts beat one long one |
| Satorras, Welling, *Neural Enhanced Belief Propagation on Factor Graphs*, arXiv 2003.01998 [abstract] | A factor-graph GNN runs alongside BP and **corrects the BP messages every iteration** (it does not restart). Gains on LDPC over bursty channels | The message-correction alternative to prior replacement. It runs every iteration, so it has to be very cheap |
| Maan, Paler, *Astra*, arXiv 2408.07038 [abstract] | GNN message passing for qLDPC. Astra+OSD makes progressively fewer OSD calls than BP+OSD as noise drops, so it is faster | Shows the win comes from avoiding the expensive fallback, not from the GNN being cheap |
| Rosseel et al., *BP-RNN diversity + OSD*, arXiv 2206.12150 [abstract] | Several BP-RNNs specialised on absorbing-set error classes, then OSD | Diversity across decoders instead of depth (see Track C) |
| Buchberger et al., *Learned Decimation for NBP*, arXiv 2011.02161 [abstract] | NBP alternates with guessing / learned decimation of the least reliable bit | Decimation is the "fix the weakest bits" idea in BP-SGT, done with BP messages retained |

### 2.2 Post-processing that keeps the BP messages (no restart)

| work | mechanism | numbers |
|---|---|---|
| IBM Quantum, *Relay-BP*, arXiv 2506.01779 [full text] | Memory BP: the bias is Λ_j(t) = (1-γ_j) Λ_j(0) + γ_j M_j(t-1). Memory strengths γ_j are **disordered per node and can be negative** (to escape trapping sets). Several such runs ("legs") are chained, **each leg initialised with the previous leg's final marginals** | Relay-BP-1 reaches error rates orders of magnitude below BP within 30 iterations on the gross code. It fits a real-time FPGA budget of about 600 iterations |
| Ye, Delfosse, *PriorTilt*, arXiv 2611.13373 [full text] | Plain BP for 60 iterations, then rounds of 6 iterations. Before each round, bits whose posterior sum is below θΛ_j are "error-prone". Each one gets a random-sign offset scaled by the extremes of its recent posteriors and outgoing messages. **Messages are kept across rounds; offsets replace, not accumulate**. 14 scalar parameters (3 phases), fitted by coordinate descent **only on frames still unconverged after the first 60 iterations** | Fewer than 0.5 % of priors perturbed per round. 610x lower LER than min-sum at the same 18,060-iteration cap on BB144. 1.77x faster than Relay-BP-5 at equal LER |
| BP-SF (syndrome flipping) and its GPU version, Wang, Zhao, Li, Mueller, arXiv 2610.13879 [abstract] | Independent BP trials on perturbed syndromes, chosen from the bits whose hard decision oscillates most. **Trials run concurrently on a GPU** | 13x lower p99.9 call latency than an eight-chain Relay-BP GPU baseline on BB144 |

PriorTilt is our BP-SGT without the network: pick unreliable bits, change only their priors, and
run BP again. It differs from our warm-start experiment, which learned almost nothing, in four
ways: (a) a long plain-BP phase first, (b) very short rounds (6 iterations), (c) a sparse,
threshold-gated set of bits, not a fixed top-k, and (d) training only on frames still failing
after the first phase. Our warm-start run trained on BP(10) states with k = 0.1-0.5 n, which is
far from this regime. That is a hypothesis worth testing (Track B), not a proven result.

### 2.3 Cheaper or faster-converging BP iterations

| work | mechanism | relevance |
|---|---|---|
| Nachmani et al. 2016/2018; Lugosch, Gross, *Learned BP with simple scaling*, arXiv 1901.08621 [abstract] | Per-edge weights unrolled over iterations. Simple scaling with a few shared weights is often enough | Few parameters, zero extra latency |
| Dai et al., *Learning to Decode Protograph LDPC Codes*, arXiv 2102.03828 [abstract] | Neural min-sum with **one weight per base-graph edge type** (independent of Z). **Iteration-by-iteration greedy training**, which the authors say favours fast convergence, in line with early termination. Length/rate-compatible training over several liftings | The direct recipe for 5G: up to 1 dB over plain MS, and faster convergence means fewer iterations at the same FER |
| Wang, Terrill, Wesel, Divsalar, *Degree-specific neural weights + RCQ*, arXiv 2310.15483 / 2107.04221 [abstract] | Weights shared by check and variable degree, with the same FER as per-node weights. Identifies a gradient explosion in neural LDPC training and fixes it | Weight sharing for long codes |
| Kwak et al., *Boosting learning for LDPC error floor*, arXiv 2310.07194; *Boosted neural decoders for 6G*, arXiv 2405.13413 [abstract] | A two-stage NMS: the post decoder is trained only on words the first decoder fails on. Block-wise training schedule. Separate weights for unsatisfied checks | FER below 1e-9 on 5G LDPC with **no extra module at inference**. This is the zero-overhead baseline every hybrid must beat |
| Ren et al., *Generalized adjusted min-sum for 5G*, arXiv 2310.15801 [abstract] | Fixed-point GA-MS within 0.1 dB of float BP | 28 nm ASIC: 24.42 Gbps at **4 iterations**. Shows how far good min-sum goes |
| *Learning quantization in LDPC decoders*, arXiv 2208.05186 [abstract] | Learns message quantization for min-sum | fp16 / int8 messages on GPU |

### 2.4 Scheduling

* **Layered (row-sequential) scheduling** converges in about half the iterations of flooding at
  equal FER and is the default in hardware 5G decoders (Li et al., Sensors 2022 [abstract]; Kang et
  al., arXiv 2011.13147 [abstract]). On a GPU at B = 1 it trades fewer iterations for 46 (BG1) or
  42 (BG2) sequential layer steps per iteration. Whether that is faster at B = 1 has to be
  **measured, not assumed** (Track A2).
* **Learned scheduling** (RELDEC, Habib, Beemer, Kliewer, arXiv 2112.13934 [abstract];
  RL-clustered parallel scheduling, Ozkan et al., Entropy 2026 [abstract]; color-clustered RL
  scheduling for qLDPC, arXiv 2609.20236 [abstract]) learns which check clusters to update
  first. The color-clustered version updates conflict-free node classes in parallel (11 classes
  instead of 288 nodes per iteration), which suits a GPU.

### 2.5 Neural decoders that replace BP (transformers, SSMs, recurrent MP)

| work | point |
|---|---|
| ECCT (Choukroun, Wolf, 2022); CrossMPT (Park et al., arXiv 2405.01033 [abstract]); EfficientMPT (Park et al., ICLR 2026, already ablated in `SparseGT_BP/ABLATION_EEC.md`) | Attention decoders. CrossMPT separates magnitude and syndrome tokens with H-masked cross attention |
| Levy, Choukroun, Wolf, *Accelerating ECCT*, arXiv 2410.05911 [abstract] | Ternary weights (multiplication-free), code-aware heads, Tanner-graph spectral positional encoding. 90 % compression, at least 224x lower arithmetic energy |
| *5G LDPC linear transformer*, arXiv 2501.14102 [abstract] | O(n) attention for 5G NR LDPC, compared with BP |
| Gusev et al., *Mamba message-passing decoder (MMPD)*, arXiv 2605.10681 [abstract] | Local Tanner-edge aggregation + bidirectional Mamba. 0.45 dB over CrossMPT on (1056,880), 1.5x less memory |
| Gusev, Artemasov, *Neural Syndrome Flow (NSF)*, arXiv 2612.00301 [full text] | A recurrent decoder: persistent variable- and check-node states (d = 64), one shared transition over up to 12 iterations, **state-dependent edge gates**, the soft syndrome recomputed every step and fed back, deep supervision weighted by γ^(T-t) with γ = 0.9. Removing the edge gates raises BER 7x at 4 dB. 2.2-3.0x fewer FLOPs than EfficientMPT, rising to **8-11x with syndrome early stopping** |
| Kwon et al., *Embedded Neural BP (E-NBP)*, arXiv 2612.01012 [abstract] | BP with d-dimensional vector messages. Check-node update per dimension (cheap), variable-node update mixes dimensions. On CCSDS (128,64) at 6 dB: 98.1 % lower BER than CrossMPT with 73.7 % fewer FLOPs than EfficientMPT |
| Guo et al., *BeliefFlow*, arXiv 2612.30168 [abstract] | Continuous-time vector edge states, destination-excluded attention, gated box-plus, randomised retry trajectories |
| Yuan et al., *On the design and performance of ML-based decoders*, arXiv 2410.15899 [abstract] | **OSD outperforms ECCT and CrossMPT** in the short/medium regime. A useful sanity check: attention decoders are not yet better than classical post-processing |

The trend in late 2026 is away from attention and back to recurrent sparse message passing with
vector states and gates (NSF, E-NBP, BeliefFlow). That fits a GPU latency goal: per-iteration cost
is O(E d), and early stopping applies directly.

### 2.6 Stopping, failure prediction and ensembles

| work | point |
|---|---|
| Bezner, Krieg, ten Brink, *Dynamic early termination of sequential ensembles (DET)*, arXiv 2609.26215 [abstract] | Ensemble members (layered NMS) run one at a time; a decision tree on the candidate list estimates the risk that another member would help and stops. Only **1.04-1.15 members on average** at FER 1e-3; 39x less BP work on 802.11 (648,540) |
| Krieg, Bezner, ten Brink, *Joint end-to-end training of weighted BP ensembles*, arXiv 2610.33559 [abstract] | Train the ensemble with a best-member objective. With 10 members: 0.66 dB over one BP on a (64,32) PEG code. Each member alone is worse; the gain comes from complementary failures |
| Carty et al., *Graph neural post-selection*, arXiv 2610.00504 [abstract] | A GNN predicts decoder failure from syndromes and BP posteriors **without running the decoder again** |
| Akyildiz, Mahdavifar, *Cost-aware neural early stopping for LC-OSD*, arXiv 2603.20385; Li, Yu, NMS-OSD hybrids, arXiv 2404.14165 and 2509.25580 [abstract] | Learned stopping of the expensive stage, trained against an explicit cost |

### 2.7 GPU systems for 5G LDPC

* **DecodeX** (arXiv 2511.02952) [full text] benchmarks FlexRAN (AVX-512), ACC100 and NVIDIA
  Aerial on H200, RTX 3090 and RTX 6000 Ada. GPU latency is nearly insensitive to SNR (fixed work
  per call). Decoding many transport blocks concurrently across CUDA streams gives **up to 20x
  lower kernel latency** than sequential decoding. **Host-device transfer and orchestration
  dominate end-to-end latency**. The authors list kernel fusion and persistent kernels as the
  next optimisations.
* NVIDIA Aerial's PyAerial LDPC decoder defaults to **10 iterations**, with optional FP16
  (`half_precision`) and a throughput mode (Aerial docs). A production GPU decoder therefore runs
  far fewer iterations than our BP(50) baseline. Our latency claims should also be checked against
  a 10-20 iteration layered min-sum baseline.

### 2.8 GNN efficiency tricks from the general ML literature, mapped to this problem

Many of these tricks are **already in the repo** (`PooledGNN_BP/README.md`, `SparseGT_BP`,
`DualAttention_BP`), with roughly null results on the long codes. The table says which ones are new.

| trick | status in repo | expected effect on latency | verdict |
|---|---|---|---|
| Hierarchical pooling / coarsening (DiffPool, MultiScale MeshGraphNets, arXiv 2210.00612; Hierarchy-GBP, arXiv 2610.06978: solve global error on a coarse graph, then refine locally) | PGNN BiDiffPool; 5G protograph pooling | Pooling to the base graph is an index-add, close to free. Hierarchy-GBP is the useful framing: the coarse graph should fix *global* error modes, so BP needs fewer iterations | Re-use as a **base-graph-only** module (D1); the PGNN `abl_nopool` / `abl_topk` kernels were never launched |
| Attention variants (EEC, linear, dual attention) | EEC ablation, DAT | Module cost only; F1 says the module is not the mean-latency bottleneck | Done; no further work |
| Structural encodings (RWSE, Laplacian PE) | RWSE in PGNN/DAT | Precomputed, no latency cost | Done |
| Pre-norm, residuals, dropout, FFN (GNN+) | PGNN, DAT | None | Done |
| Weight sharing across stages / iterations | All hybrids | None at inference | Done |
| Hard-example mining / boosting | All hybrids (BP(10) failures) | None | Done; switch to boosting on *final* failures (Kwak) |
| **Recurrent node/edge states with gates (NSF, E-NBP)** | Not tried | O(E d) per step, supports early stopping | **New: D2** |
| **GNN-to-MLP / GNN-to-NMS distillation** (GLNN, arXiv 2110.08727: distilled MLPs 146-273x faster than GNNs on node classification) | Not tried | Removes the graph aggregation from the module, or folds it into per-edge weights | **New: D3** |
| **Quantization** (fp16 / int8 GNN; ternary ECCT; INT8 GNN on FPGA, arXiv 2609.28144) | FastDAT fp16 for the module only | Halves module memory traffic | **New: D4**, measure FER |
| **Adaptive computation / learned halting** (looped transformers, arXiv 2607.20519: post-hoc confidence readouts often match learned halting gates) | Not tried | Cuts iterations on easy frames and stops hopeless ones | **New: B4 / D5** |
| **Deep supervision weighted toward early iterations** (Dai greedy training; NSF γ weighting) | BP-SGT supervises each stage equally | Trains the decoder to converge *earlier*, which is what lowers mean latency | **New: E1** |

---

## 3. Where the gap is

1. **No paper in this survey reports GPU latency at equal FER for a BP + learned-module hybrid
   on 5G codes of length 700-1400.** The classical-LDPC hybrid papers report BLER at equal
   iterations. The qLDPC papers report FPGA iteration budgets. A clean FER-vs-latency Pareto
   result on 5G BG1 would be new, whichever way it comes out.
2. **A learned, message-retaining, sparse prior perturbation** (a learned PriorTilt or
   Relay-BP leg) has not been applied to classical 5G LDPC. It combines our top-k selection with
   the one property our hybrids lack: BP state survives the module call.
3. **Batch-dimension diversity at B = 1.** At B = 1 the T4 is launch-bound and almost idle
   (F3: latency is flat from n = 96 to n = 1536). Running K diverse decoders side by side in the
   batch dimension costs almost no extra latency. The qLDPC GPU work (BP-SF trials, Relay-BP
   chains) exploits this; the classical-LDPC hybrid literature does not.

---

## 4. Plan

Five tracks, ordered by expected latency payoff per unit of work. Each experiment lists its
hypothesis, design, the rows to compare, a go/no-go rule and the Kaggle cost. Default codes: 5G
BG1 (704,528) and (1408,1056) for the main result, MacKay (204,102) and CCSDS (128,64) as the
codes where hybrids already win, 5G BG2 (256,128) as a mid-size check.

### Phase 0: measurement harness (prerequisite, about 2 days, no training)

1. **One benchmark script for every row**, built on `FastDAT_BP/bench_t4.py`. It reports the
   metrics of the evaluation rule (Section 1) and an FER-vs-latency curve. Latency is swept by
   varying the iteration cap and the schedule, so each decoder gives a curve, not a point.
2. **Fix the large-batch regression of the fast engine.** Compact the batch every `check_every`
   iterations inside a BP run, not only at stage boundaries, by re-capturing CUDA graphs for a
   small set of power-of-two batch buckets. Keep the masked path for B <= 64. Go: B = 1024
   throughput at least 90 % of the original `bp_decode` while keeping the B = 1 gain.
3. **Add production baselines**: layered offset min-sum with 10 and 20 iterations (the Aerial
   default), and boosted NMS (Kwak et al., code at github.com/ghy1228/LDPCErrorFloor).

Cost: 1 T4 session of about 1 h per code group. Output: `Research_Plan/results/baseline_pareto.md`.

### Track A: make each BP iteration cheaper and converge sooner (highest expected payoff)

Reason: F1 and F5. Mean latency equals (iterations of the first run) x (cost per iteration).
Both factors can be cut without any module.

* **A1. Protograph-shared neural offset min-sum in fp16** (Dai et al. + step 4).
  One offset and one scale per (base-graph edge, iteration) for the first 10 iterations, then
  shared. Train with iteration-by-iteration greedy training, mixing lifting sizes Z of the same
  base graph. Messages in fp16 (min-sum has no tanh, so no SPA underflow).
  Rows: SPA BP(50), layered OMS(10/20), NOMS-proto fp16 (flooding), NOMS-proto fp16 (layered).
  Go: matches BP(50) FER at >= 30 % lower B = 1 mean latency on 5G 1408.
  Cost: about 20 min training per base graph; one profiling session.
* **A2. Layered versus flooding on the GPU, measured.** Implement layered decoding as 46/42
  layer steps captured in one CUDA graph per block of iterations. Compare B = 1 latency and
  throughput at equal FER. A plausible outcome is layered winning at large B and flooding at
  B = 1. Report both, since they answer different deployment questions.
* **A3. Fused check-node kernel.** A Triton or `torch.compile` kernel for one min-sum iteration on
  the padded layout (`fastdat/layout.py`) cuts the 31 ops per iteration to 2-3 kernels. Go: >= 2x
  lower per-iteration time at B = 1024 with identical decisions.
* **A4. Latency-weighted deep supervision (E1, applied to A1).** Loss = Σ_t w_t BCE(t), with
  w_t larger at early t. The model is rewarded for converging early, not only for converging. A
  sweep over γ in {0.7, 0.9, 1.0} (NSF uses 0.9).

### Track B: when and how the module runs (the fix for F2)

* **B1. Asymmetric schedule (Gong et al. style).** First run T0 in {20, 30, 50}, then R short
  runs of T in {5, 10} with the module between them, i.e. T0 + R x T. Retrain BP-SGT/BP-DAT on
  BP(T0) failures (the schedule study used 5x10 weights, so task 1 was inference-only).
  Rows: BP(T0 + R T), the module with T0 = 10 (current), and the module with T0 in {20, 30, 50}.
  Go: at equal latency on 5G 1408, BLER <= 0.8x BP. Cost: 80 min training per code and T0 value;
  start with T0 = 30 on 704 and 1408 only.
* **B2. Message-retaining sparse offsets: a learned PriorTilt.** After a plain-BP phase, every 6
  iterations:
  1. an eligibility gate (posterior sum below a learned threshold, or the bit's hard decision
     oscillated in the last round) selects bits; no fixed k;
  2. the module outputs an offset for eligible bits only, from the same token features as BP-SGT
     plus PriorTilt's statistics (min/max of posterior and outgoing messages over the round);
  3. **c2v/v2c messages are kept**; offsets replace the previous round's offsets.
  Train only on frames still failing after the plain-BP phase. Gradients flow through the short
  rounds only (truncated BPTT), which also makes training cheaper.
  Ablations: the hand-tuned PriorTilt (14 parameters, no network) and the learned version.
  The hand-tuned version is the honest baseline: if it matches the learned one, the network is
  not needed.
  Go: beats B1 at equal latency, or matches it with fewer module calls. Cost: about 1 day of
  implementation (it reuses `sgt_decoder.py` selection and `bp_stage`), 80 min training per code.
* **B3. Trigger the module on a stuck signal, not on a fixed iteration.** Candidate signals,
  each cheap on GPU: unsatisfied-check count not decreasing for 3 iterations; the number of bits
  whose sign flipped in the last 2 iterations (oscillation); |L| growth stalling. Calls happen
  only when the frame stalls. Go: fewer module calls per frame at equal FER than a fixed schedule.
* **B4. Give up early on hopeless frames.** A tiny classifier (MLP on syndrome weight trajectory,
  iteration count, mean |L|) predicts "will not converge within the budget" after the first run,
  in the spirit of graph neural post-selection (arXiv 2610.00504). A predicted failure goes
  straight to the expensive path (OSD, or HARQ retransmission in a real system) instead of
  burning 40 more iterations. Go: at 3.0 dB on 5G 1408 (27.7 % of frames reach the module),
  p95 latency down >= 30 % at <= 10 % FER loss.

### Track C: use the idle GPU at B = 1 (width instead of depth)

Reason: F3. At B = 1 the GPU runs one frame's tiny kernels, and latency is the same for n = 96
and n = 1536. K copies of a frame cost about the same as one.

* **C1. K-way parallel diversity.** When a frame fails the first run, expand it to K in {4, 8,
  16} rows in the batch dimension, each with a different perturbation. Candidates: K module
  outputs from different dropout masks or noise seeds, K PriorTilt sign draws, or K Relay-style
  legs with different disordered memory strengths. Take the first row that satisfies the
  syndrome (or the lowest-weight correction among those that do). Train the module with a
  best-of-K loss (Krieg et al.'s best-member objective), so the K outputs learn to be
  complementary.
  Rows: sequential module calls (current) against K-parallel, at equal latency.
  Go: the same BLER as 5x40 at the latency of about 2 short rounds.
* **C2. Dynamic termination over the K rows or sequential members** (DET, arXiv 2609.26215):
  stop as soon as a learned risk estimate says another member is unlikely to help.
* **C3. Multi-codeword concurrency.** DecodeX reports up to 20x lower kernel latency from
  decoding many transport blocks concurrently. Measure our engine with code blocks from several
  users packed into one batch, since in a real slot B = 1 rarely holds.

### Track D: lean module architecture (lower priority; affects p95 and low SNR)

* **D1. Base-graph-only module for 5G.** Pool bit and check states to the 46x68 (BG1) or 42x52
  (BG2) protograph by index-add (already in PGNN), run 2-3 dense layers there, and broadcast
  back. The cost is independent of Z and close to free. First launch the never-run PGNN ablations
  `abl_nopool` and `abl_topk` to learn whether pooling was ever the useful part.
* **D2. Vector-message BP as the module (E-NBP / NSF style).** Replace the GNN with 2-4
  iterations of d = 8-16 vector BP on the Tanner graph, with per-dimension check updates and
  state-dependent edge gates, fed by the scalar BP messages. It has the same graph and
  memory layout as BP, so it fits into the same CUDA graph and fused kernel (A3).
* **D3. Distillation.** Distill the best trained module (BP-GNN or BP-DAT) into (a) per-edge
  learned weights for the next BP run, i.e. a module-free NBP, or (b) a 2-layer MLP on local
  features (GLNN). Go: >= 80 % of the teacher's FER gain at <= 25 % of its cost.
* **D4. fp16 and int8 module.** Already partly in FastDAT (fp16 changed decisions on 25 of
  ~40k frames on 704 with the same FER). Extend to int8 weights with quantization-aware training.
* **D5. Learned halting inside the module.** The module also outputs P(frame will converge in the
  next round). Below a threshold, the frame goes to B4's expensive path.

### Track E: training recipe changes (apply inside A, B and D)

* **E1.** Latency-weighted deep supervision (see A4).
* **E2.** Boosting on final failures: train the module on frames that the *full* current
  decoder fails, not BP(10) failures (Kwak et al.; Gong et al. step 3-4 mixes 50/50 easy/hard).
* **E3.** Train on a mix of Eb/N0 that matches the operating point, since at 3.25-3.5 dB only
  1.7-8.3 % of frames reach the module on 5G 1408.
* **E4.** Multi-seed selection (Gong et al. train 10 seeds and keep the best). Given our 12-25 %
  run-to-run noise, at least 2 seeds per final config are needed to claim a difference.

### Order of work and decision points

| step | work | needs GPU training? | decision it feeds |
|---|---|---|---|
| 1 | Phase 0 harness, engine throughput fix, production baselines | no | the Pareto front every result is plotted against |
| 2 | A1 + A4 (proto NOMS fp16, latency-weighted loss), A2 measurement | about 20 min per base graph | if A1 already dominates every hybrid at equal latency, the hybrid has to beat **A1**, not BP(50) |
| 3 | B1 (T0 = 30) on 704 and 1408, with the existing SGT/DAT modules | 80 min per code | whether the hybrids lose on long codes only because of the restart schedule |
| 4 | B2 hand-tuned PriorTilt, then learned PriorTilt, on the best BP from step 2 | 80 min per code | message-retaining vs restart |
| 5 | C1 K-parallel diversity on the winner of step 3/4 | 80 min per code (best-of-K loss) | width vs depth at B = 1 |
| 6 | B3, B4 / D5 stuck trigger and halting | small classifier, minutes | p95 and low-SNR latency |
| 7 | D1-D4 only if the module is still a visible part of p95 after steps 3-6 | 80 min per code | module cost |

Budget estimate: steps 1-2 fit in about one week of Kaggle quota on one account. Steps 3-5 are
about 2 x 80 min per code per variant. With 4 variants on 2 main codes that is about 21 GPU
hours, i.e. one week spread over the three own accounts (two T4 queues each). Profiling must run
in one process per session.

### What a positive and a negative result look like

* **Positive:** on 5G 1408 at 3.0-3.5 dB, a learned decoder lies on or below the A1 / layered
  OMS Pareto front in both B = 1 mean and p95, with B = 1024 throughput not worse than BP(50).
* **Negative but publishable:** a learned module cannot beat a well-trained protograph NOMS at
  equal GPU latency on long 5G codes, because over 90 % of frames converge before the module runs
  and each call costs 18-45 BP iterations. That is still a clear, measured answer, and it locates
  the useful regime (short codes, error floor, low SNR p95) precisely.

---

## 4b. Update 2026-12-23: newer papers and what we take from them

Context: by Exp 14 the layered hybrid (persistent BP front, K = 4 learned copies, likelihood selection) is
0.16-0.50 ms per B = 1 decode on a T4 at 2.2-2.7x lower FER than BP-SGT 5x40. Our own ablations decide
which new ideas are worth GPU time: protograph pooling gave the same FER as a local module, and the v2
module (message features, edge-gated attention) was about equal to v1. **Module capacity is not the
limit**, so generic GNN-architecture advances have low expected value here. What produced our gains
is the K-copy ensemble with a best-of-K loss and likelihood selection, plus GPU work on the BP itself.

| Paper | Idea | Decision |
|---|---|---|
| Krieg, Bezner, ten Brink, *SECS: soft ensemble-combining stage*, arXiv 2608.09563 [full text] | Shallow diverse BP members are poor correctors but good sorters: sum their clipped extrinsics into one LLR, then re-encode (OSD) | **Adopt in part**: a last-chance round that starts plain BP from the combined extrinsics of the K copies (cheap reduction). OSD rejected on 704 / 1408: Gaussian elimination at B = 1 costs far more than our budget |
| *Row-Boosted Ensemble BP*, arXiv 2608.09560 [full text] | Each member boosts the check messages of a few rows (beta in 0-12); gate decoder first; ML-in-list; 5G NR BG1 (144,96) tested | **Adopt as a learned variant**: per-copy learned check-message weights (per iteration and base edge type) need no module at all and run inside the persistent kernel; this is also the "learned static" control our K-copy GNN never had |
| *PanDEMonium*, arXiv 2612.17800 [full text] | K copies with fixed random prior perturbations race in parallel, first valid wins; 2.4x lower p99 than Relay-BP | **Reject the first-valid rule**: on classical codes it picks wrong codewords (our Exp 6-9); keep copy-0 gating and likelihood selection. Keep the "free parallel copies at B = 1" idea (already ours) |
| Joint end-to-end training of weighted BP ensembles, arXiv 2610.33559 [abstract] | Best-member objective trains complementary members | Already our `train_kway` (best-of-K + 0.1 mean); closest published match |
| *WideBP*, arXiv 2612.10436 [abstract] | Wider not deeper: parallel branches, each pruning different faults | Same direction as our copies; quantum-specific pruning not applicable |
| Papageorgiou, Paliouras, *Core-lock scheduling for 5G NR*, arXiv 2611.08400 [full text] | Layered NMS skips extension layers once the normalised core syndrome <= 0.2; 10-31 % lower latency, no BLER loss | **Deferred**: needs an info-bit (core-only) stopping rule and BLER metric, while all our FER numbers count every code bit; our rate-matched codes have only ~6-8 extension rows |
| Malek, *GBPNet*, arXiv 2611.06874 [full text] | Cascaded variable-node sublayers + learned message scaling, progressive and high-SNR training; beats CrossMPT on short codes | **Reject the architecture** (more work per iteration, short codes only); **keep the training tricks** (progressive / high-SNR) as candidates for the neural layered SPA |
| C&R residual BP, arXiv 2610.14387; enhanced IDS for 5G, arXiv 2611.09184 [abstract] | Informed dynamic scheduling cuts iterations | Reject for GPU: residual scheduling is sequential and kills parallelism |
| Score-based ECC decoder, arXiv 2605.28358; BeliefFlow, arXiv 2612.30168 [abstract] | Denoising / continuous-time neural decoders | Reject: many network evaluations per frame, far above a 0.2 ms budget |
| GNN theory and rewiring (over-squashing surveys 2605.00951, ERR 2603.11944, S3GNN 2605.23467, sheaf resistance 2610.04157) [abstract] | Long-range information flow in deep GNNs | Reject: our module is shallow and its capacity is not the bottleneck (pooling did not help); 2601.07419 (position paper) also finds these fixes rarely matter in practice |

GPU-side items added from our own Exp 14 measurements (not from a paper): a fixed overhead of about
0.05-0.09 ms per B = 1 decode outside the iterations (Python, Triton launcher, small copies) and a
per-tile dependent load of bit indices plus a second syndrome pass per iteration. Exp 16 tests CUDA-graph
launch, a register-resident generated kernel (`lh/regkernel.py`) and a syndrome taken inside the layered pass.

What "state of the art" can honestly mean for this work: lowest measured B = 1 latency on a T4 at a given
FER for these three 5G NR codes, against same-session baselines that include layered SPA at a high
iteration cap, a learned (boosted) neural min-sum, and the original BP-SGT, with FER curves at 4 or more
Eb/N0 points and at least 100 frame errors wherever a ratio is claimed. No claim against cuPHY, FPGA or
ASIC decoders unless they are measured.

---

## 5. References

Read in full text for this survey: DecodeX (2511.02952), PriorTilt (2611.13373), Neural Syndrome
Flow (2612.00301), Relay-BP (2506.01779), Gong-Cammerer-Renes feedback GNN (2310.17758); for the
2026-12-23 update also SECS (2608.09563), Row-Boosted Ensemble BP (2608.09560), PanDEMonium (2612.17800),
Core-lock scheduling (2611.08400) and GBPNet (2611.06874).
All others: abstract only.

Hybrids and post-processing
- Cammerer, Hoydis, Aït Aoudia, Keller. Graph Neural Networks for Channel Decoding. arXiv 2207.14742
- Gong, Cammerer, Renes. Graph Neural Networks for Enhanced Decoding of Quantum LDPC Codes. arXiv 2310.17758
- Satorras, Welling. Neural Enhanced Belief Propagation on Factor Graphs. arXiv 2003.01998
- Maan, Paler. Machine Learning Message-Passing for the Scalable Decoding of QLDPC Codes (Astra). arXiv 2408.07038
- Rosseel, Mannoni, Fijalkow, Savin. Decoding Short LDPC Codes via BP-RNN Diversity and Reliability-Based Post-Processing. arXiv 2206.12150
- Buchberger et al. Learned Decimation for Neural Belief Propagation Decoders. arXiv 2011.02161
- IBM Quantum team. Improved Belief Propagation Is Sufficient for Real-Time Decoding of Quantum Memory (Relay-BP). arXiv 2506.01779
- Ye, Delfosse. PriorTilt: Decoding Quantum LDPC Codes with Sparse Perturbations of BP Priors. arXiv 2611.13373
- Wang, Zhao, Li, Mueller. GPU-Based Parallel BP Decoding for Quantum LDPC Memory. arXiv 2610.13879

Learned BP and scheduling
- Lugosch, Gross. Learned Belief-Propagation Decoding with Simple Scaling and SNR Adaptation. arXiv 1901.08621
- Dai et al. Learning to Decode Protograph LDPC Codes. arXiv 2102.03828
- Wang, Terrill, Wesel, Divsalar. LDPC Decoding with Degree-Specific Neural Message Weights and RCQ Decoding. arXiv 2310.15483
- Kwak, Yun, Kim, Kim, No. Boosting Learning for LDPC Codes to Improve the Error-Floor Performance. arXiv 2310.07194
- Kwak et al. Boosted Neural Decoders: Achieving Extreme Reliability of LDPC Codes for 6G Networks. arXiv 2405.13413
- Ren, Harb, Shen, Balatsoukas-Stimming, Burg. A Generalized Adjusted Min-Sum Decoder for 5G LDPC Codes. arXiv 2310.15801
- Learning Quantization in LDPC Decoders. arXiv 2208.05186
- Habib, Beemer, Kliewer. RELDEC: Reinforcement Learning-Based Decoding of Moderate Length LDPC Codes. arXiv 2112.13934
- Moradi, Kim, Chou. Conflict-Free Color-Clustered Sequential BP Decoding of QLDPC Codes via RL. arXiv 2609.20236
- Kang et al. Generalized MIM Quantized Decoding of LDPC Codes with Layered Scheduling. arXiv 2011.13147

Neural decoders
- Park et al. CrossMPT. arXiv 2405.01033
- Levy, Choukroun, Wolf. Accelerating Error Correction Code Transformers. arXiv 2410.05911
- 5G LDPC Linear Transformer for Channel Decoding. arXiv 2501.14102
- Gusev et al. Scalable Mamba-Based Message-Passing Neural Decoder. arXiv 2605.10681
- Gusev, Artemasov. Recurrence Strikes Back: Efficient Neural Decoding Beyond Transformers (NSF). arXiv 2612.00301
- Kwon et al. Embedded Neural Belief Propagation. arXiv 2612.01012
- Guo et al. BeliefFlow. arXiv 2612.30168
- Yuan et al. On the Design and Performance of Machine Learning Based Error Correcting Decoders. arXiv 2410.15899

Stopping and ensembles
- Bezner, Krieg, ten Brink. When to Stop? Dynamic Early Termination of Sequential Ensembles. arXiv 2609.26215
- Krieg, Bezner, ten Brink. Joint End-to-End Training of Weighted BP Decoder Ensembles. arXiv 2610.33559
- Carty, Noszko, Roffe, Bondesan. Graph Neural Post-selection for Quantum Error Correction. arXiv 2610.00504
- Akyildiz, Mahdavifar. Cost-Aware Neural Early Stopping for LC-OSD Decoders. arXiv 2603.20385
- Li, Yu. Boosting OSD of Short LDPC Codes with Simple Neural Network Models. arXiv 2404.14165

GPU systems and general GNN efficiency
- DecodeX: Exploring and Benchmarking of LDPC Decoding across CPU, GPU, and ASIC Platforms. arXiv 2511.02952
- NVIDIA Aerial cuPHY / PyAerial LDPC documentation. https://docs.nvidia.com/aerial/cuda-accelerated-ran/
- Fortunato et al. MultiScale MeshGraphNets. arXiv 2210.00612
- Cheng et al. Hierarchy-GBP: Accelerating Factor Graph Inference via Abstraction and Recovery. arXiv 2610.06978
- Zhang, Liu, Sun, Shah. Graph-less Neural Networks (GLNN). arXiv 2110.08727
- Popescu, Sáez de Ocáriz Borde, Liò. Adaptive Depth in Looped Transformers. arXiv 2607.20519
- Cardini et al. Integer Quantization of GNNs for Real-Time FPGA Track Finding. arXiv 2609.28144

## 4c. Novelty check for a paper (2026-12-24)

Our learned part = plain-BP anchor copy + K-1 copies with learned prior offsets from a GNN on the BP state, trained
with a best-of-K (winner-take-all) loss, ML (correlation) selection, run only on frames BP has not solved.
Closest prior work found (abstracts read; arXiv):

| paper | what it does | overlap with ours |
|---|---|---|
| Krieg, Bezner, ten Brink, "Joint End-to-End Training of Weighted BP Decoder Ensembles", arXiv 2610.33559 | learns ensemble diversity via per-member Tanner-graph edge weights; compares 4 ensemble losses, **best-member training wins**; (64,32) PEG and CCSDS (128,64), 10 members ~0.66 dB at FER 1e-4 | **same training objective (best-of-K / MCL)**; theirs is input-independent weights, short codes, no latency study |
| Bezner, Krieg, ten Brink, "Row-Boosted Ensemble BP" (RBE), arXiv 2608.09560 | untrained: members boost outgoing messages of a few check rows; 5G BG1 (144,96), 32 members: FER 1.6e-2 -> 1.6e-3 vs BP-20 | strong untrained 5G ensemble baseline we must beat |
| Krieg et al., "Comparative Study of Ensemble Decoding for Short LDPC", arXiv 2410.23980 | MBBP, AED, scheduling, noise-aided (NED), saturated BP, ML selection | NED = our random-gauss baseline |
| Ismail, Le Bidan, Dupraz, "Learning Variable Node Selection for Multi-Round BP", arXiv 2507.03461 | syndrome-based NN predicts which VNs multi-round BP should perturb | learned, state-dependent perturbation choice (sequential rounds, not parallel) |
| Raviv et al., "CRC-Aided Learned Ensembles of BP Polar Decoders" | learned ensemble with gating, polar codes | learned ensembles |
| Krieg et al., "SECS", arXiv 2608.09563 | combine shallow members' messages + OSD re-encoding -> near-ML, low latency | low-latency ensembles + OSD |

Consequences: best-of-K training of BP ensembles is not new on its own. What is not covered by these papers:
state-dependent (GNN) perturbations conditioned on the stalled BP state; compute spent only on unsolved frames
(adaptive test-time compute); long 5G codes (704-1408); measured B = 1 GPU latency. Any paper must include an untrained
ensemble baseline (noise-aided, RBE) at equal K in the same session (exp24 covers noise-aided and PriorTilt).
