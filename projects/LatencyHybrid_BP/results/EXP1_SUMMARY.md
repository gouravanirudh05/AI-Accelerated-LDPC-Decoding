# Experiment 1 summary (T4, one session, 2026-12-21; kernel gouravanirudh/lh-ldpc-exp1-t4)

Full tables and Pareto plots: `exp1_t4/results/exp1/REPORT.md`, `pareto_*.png`.

| code | BP(50) original: FER @op (errors), B=1 mean / p95 | SPA flood(50), lh engine | same FER? |
|---|---|---|---|
| 5G (256,128) @3.5 dB | 1.07e-4 (22), 3.60 / 5.11 ms | 1.12e-4 (23), 1.04 / 1.44 ms | yes |
| 5G (704,528) @3.75 dB | 1.03e-4 (21), 4.85 / 6.61 ms | 1.07e-4 (22), 1.36 / 1.52 ms | yes |
| 5G (1408,1056) @3.25 dB | 4.39e-5 (9), 5.96 / 7.93 ms | 4.39e-5 (9), 1.60 / 2.11 ms | yes |

1. Engine alone: 3.5-3.7x lower B=1 mean latency, 3.5-4.4x lower p95, same frame errors.
2. B=1 latency hardly depends on the iteration cap (1408: SPA(10) 1.39 ms, SPA(50) 1.60 ms): mean
   iterations ~8 either way; only failing frames pay for a larger cap.
3. Learned protograph offset min-sum (12 min training): about 2x lower FER than SPA at a cap of 20 on
   704 and 256, slightly better on 1408, but more mean iterations (704: 6.67 vs 6.27; 1408: 9.22 vs 8.33),
   so slightly *slower* at B=1, and never reaches SPA(50)'s FER. fp16 only raises large-batch
   throughput (~1.4x). Not a B=1 latency win on a GPU (launch-bound: cheaper arithmetic does not help).
4. Row-layered decoding halves mean iterations (1408: 4.47 vs 8.33) but costs 4.5 ms at B=1 (10 layers
   in sequence); it wins only on throughput at large B.
5. Throughput at B=1024 (flood SPA): 704 16.9k cw/s (FastDAT 7.4k, original 34.2k); 1408 8.1k
   (FastDAT 4.6k, original 15.2k). Per-block compaction halved the FastDAT regression; the rest is
   the padded check-node layout (to fix later: edge-order kernels for large B).

Decision: exp2 uses the flooding SPA base (fastest at B=1 at equal FER).
