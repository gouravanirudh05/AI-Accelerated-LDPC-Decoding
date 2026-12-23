# AI-accelerated LDPC decoding (4G / 5G NR)

Belief propagation (BP) on the Tanner graph, combined with learned graph modules (GNNs, sparse graph
transformers, pooled and attention-based bipartite networks), with the goal of **lower decoding latency on a
GPU at equal or better frame error rate**. All training and timing runs happen on Kaggle T4 GPUs; every
project has a `kaggle/build_kernel.py` that bundles its sources into a self-contained Kaggle kernel.

## Repository layout

```
README.md          this file
docs/              research notes: latency survey + plan (docs/research/), background context
codes/             validated LDPC parity-check matrices with provenance (alist, manifest.json)
projects/          active work, one folder per approach (they import each other by relative path,
                   so they live side by side; run their commands from inside projects/)
  Nvidia_GNN+BP(lLatest)/  BP-GNN hybrid (NVIDIA-style GNN between BP runs); shared common/ code:
                           codes, channel, BP, training loop, evaluation, profiling
  SparseGT_BP/             BP + sparse graph transformer on the top-k least confident bits (BP-SGT),
                           EEC ablation, schedule study (BP schedules, stopping points, single vs interleaved)
  PooledGNN_BP/            BP + pooled bipartite GNN (protograph / DiffPool pooling)
  DualAttention_BP/        BP + dual-attention bipartite transformer (BP-DAT), with a general-GNN survey
  FastDAT_BP/              latency engine for the hybrids (CUDA graphs, padded tables, staged early stop)
  Latency_Analysis/        component-level latency breakdown of BP and BP-SGT
  LatencyHybrid_BP/        latency-first BP and BP + learned-module decoders: fused / persistent Triton BP,
                           learned prior offsets with BP messages kept, K-parallel copies (experiments 1-12)
  sparse_gt/               first study: validated codes, learned min-sum decoders, energy measurement
legacy/            superseded code kept for reference (not maintained)
  BP+GNN/                  early residual-corrector BP+GNN
  Basic BP Decoder Implementation/
  Transformer Approaches/  ECCT / AECCT experiments (large checkpoints are git-ignored)
```

Folders that exist only locally and are git-ignored (raw Kaggle outputs, old result dumps): `results/`,
`Results_GNN/`, `Nvidia-Sionna method/`.

## Headline results (Tesla T4, inference latency per codeword at B = 1, early stopping included)

Decoding latency of one codeword with trained models (training time is not part of any number).
All rows, caveats and per-experiment notes: `projects/LatencyHybrid_BP/results/EXP*_SUMMARY.md`.

Same session (exp10): every decoder on the fused Triton BP; FER at the COMPARISON.md operating points
(704 @3.75 dB, 1408 @3.0 dB, 256 @3.5 dB), 1 M frames, frame errors in brackets; latency mean / p99.

| 5G NR code | BP-SGT 5x10 | BP-SGT 5x40 | Fused BP(200) | LatencyHybrid, cap 200 |
|---|---|---|---|---|
| (704, 528) | 3.33e-4 (349), 0.54 / 3.91 ms | 1.04e-4 (109), 0.50 / 0.79 ms | 7.7e-5 (81), 0.35 / 0.47 ms | **3.9e-5 (41), 0.36 / 0.52 ms** |
| (1408, 1056) | 2.54e-3 (2662), 1.85 / 9.91 ms | 4.54e-4 (476), 0.53 / 0.74 ms | 4.13e-4 (433), 0.41 / 0.65 ms | **2.39e-4 (251), 0.55 / 1.81 ms** |
| (256, 128) | 1.54e-4 (162), 0.50 / 0.60 ms | 3.6e-5 (38), 0.49 / 0.68 ms | 4.5e-5 (47), 0.35 / 0.46 ms | **1.9e-5 (20), 0.35 / 0.46 ms** |

Best decoder so far (exp17): LatencyHybrid on row-layered BP with a register-resident generated kernel
(`lh/regkernel.py`) launched through a CUDA graph, 12 plain iterations inside that one launch, then K = 4 learned
copies for the few unsolved frames, cap ~100 layered iterations: FER 4.4e-5 / 1.8e-4 / 1.4e-5 (2.4-2.6x below
BP-SGT 5x40) at **0.124 / 0.281 / 0.086 ms mean** and 0.21 / 0.44 / 0.12 ms p99 -- **39x / 34x / 46x lower mean
and 53-70x lower p99 than the original BP-SGT 5x10 decoder**. Plain layered BP on the same kernel: 0.083 / 0.226 /
0.049 ms.

* The original BP-SGT decoder (`SparseGTBPDecoder.decode`, exp6) takes 4.78 / 9.66 / 3.94 ms mean on these codes:
  the LatencyHybrid decoder is 13-18x faster at 2-5x lower FER.
* Plain BP on the GPU: original `common/bp.py` BP(50) 4.3-5.7 ms -> fused Triton BP 0.33-0.37 ms (exp7) ->
  persistent row-layered BP with 16 warps per codeword 0.21 / 0.40 / 0.14 ms at lower FER (exp12).
* LatencyHybrid = fused BP for 15 iterations; the few unsolved frames get K = 4 copies (copy 0 plain BP, three
  with learned prior offsets from a protograph-pooled GNN), BP messages kept, most likely converged copy wins.

## Running

```bash
cd projects
# build a Kaggle kernel (stdlib only), push it, fetch the outputs
python LatencyHybrid_BP/kaggle/build_kernel.py --exp exp7
KAGGLE_API_TOKEN=$HOME/.kaggle/access_token kaggle kernels push -p LatencyHybrid_BP/kaggle/exp7_t4
kaggle kernels output <user>/lh-ldpc-exp7-t4 -p LatencyHybrid_BP/results/exp7_t4
```

Each project README describes its method, experiments and commands; paths in those READMEs are relative to
`projects/`. Tests: `python LatencyHybrid_BP/tests/test_mp.py` (CPU, needs torch) or the `*_smoke` Kaggle
kernels.
