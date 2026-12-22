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
Details, all rows and caveats: `projects/LatencyHybrid_BP/results/EXP*_SUMMARY.md`.

| 5G NR code | BP(50), original `common/bp.py` | BP(50), fused Triton kernel (exp7) | BP-SGT 5x10 original decoder (exp6) | LatencyHybrid, cap 50, fused BP (exp8) |
|---|---|---|---|---|
| (704, 528) | 4.50 ms mean / 7.99 ms p99 | 0.34 / 0.44 ms | 4.78 / 14.5 ms, FER 2.96e-4 | 0.48 / 0.61 ms, FER 9.3e-5 |
| (1408, 1056) | 5.99 / 10.1 ms | 0.37 / 0.57 ms | 9.66 / 28.5 ms, FER 2.69e-3 | 0.62 / 1.83 ms, FER 8.8e-4 |
| (256, 128) | 3.54 / 6.22 ms | 0.34 / 0.52 ms | 3.94 / 6.55 ms, FER 1.35e-4 | 0.53 / 0.60 ms, FER 7.2e-5 |

* Fused BP gives the same FER as the original BP(50) at 11-16x lower mean latency; per-iteration cost
  ~650 us (original) -> ~15 us (fused).
* The LatencyHybrid decoder beats BP-SGT 5x10 on all three codes in FER (1.9-3.2x lower) at 7-16x lower
  mean and 11-24x lower p99 latency. At a 200-iteration cap it beats SGT 5x40 on (704, 528) but not on
  (1408, 1056) and (256, 128) (fix under test: likelihood-based copy selection, exp9).
* FER columns: operating Eb/N0 of `projects/SparseGT_BP/results/final_comparison/COMPARISON.md`
  (3.75 / 3.0 / 3.5 dB); SGT and LatencyHybrid rows come from separate single-process T4 sessions.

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
