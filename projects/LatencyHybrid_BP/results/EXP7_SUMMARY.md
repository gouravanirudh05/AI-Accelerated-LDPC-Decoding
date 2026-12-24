# Experiment 7 summary (T4, one session, 2026-12-22; kernel gouravanirudh/lh-ldpc-exp7-t4)

Fused Triton BP (lh/fused.py): one flooding SPA / min-sum iteration = 2 kernels (K1 per frame x check:
syndrome of the current decision + new check messages + atomic bit-update accumulation; K2 per bit:
apply or freeze). Same early-stopping semantics as common.bp.bp_decode; host check + compaction every
5 / 10 / 25 iterations; CUDA graph per block. Full tables: `exp7_t4/results/exp7/REPORT.md`.

| code (op point) | BP(50) original: FER (err), B=1 mean / p99, B=4096 cw/s | Runner SPA(50) (exp1 engine) | **Fused SPA(50), check every 10** |
|---|---|---|---|
| 5G 704 @3.75 | 1.51e-4 (79), 4.50 / 7.99 ms, 42.7k | 1.49e-4 (78), 1.30 / 2.00 ms, 17.5k | **1.54e-4 (81), 0.335 / 0.436 ms, 49.4k** |
| 5G 1408 @3.25 | 5.9e-5 (31), 5.99 / 10.09 ms, 17.1k | 5.9e-5 (31), 1.57 / 2.26 ms, 8.1k | **5.7e-5 (30), 0.371 / 0.573 ms, 19.9k** |
| 5G 256 @3.5 | 1.13e-4 (59), 3.54 / 6.22 ms, 76.4k | 1.13e-4 (59), 0.99 / 1.49 ms, 76.6k | **1.14e-4 (60), 0.336 / 0.517 ms, 88.2k** |

Per-iteration latency at B = 1 (frames that never converge): original ~650 us, Runner 114-127 us,
fused 14-16 us (check/10), 9.5-12 us (check/25).

1. B = 1 mean latency: 13-16x below the original decoder on 704 / 1408 (10.5x on 256), ~4x below the exp1
   engine; p99 14-18x below the original. Same FER (frame errors equal within 1-3, i.e. noise).
2. Throughput at B = 4096 now ABOVE the original (704: 49.4k vs 42.7k; 1408: 19.9k vs 17.1k): the exp1
   engine's large-batch regression is gone.
3. Validation on 16384 frames per code: Triton vs PyTorch emulation and vs Runner -> same frames in error
   (16/16, 9/9, 24/24); 1-14 frames with other bits, all of them frames in error either way (non-converged,
   oscillating; float summation order of the atomics), 1 frame with another iteration count.
4. Host-check interval: 10 is best for the mean, 25 for p99/p95 (fewer syncs); 5 costs ~0.05 ms more.
5. Fused NMS is as fast as fused SPA (arithmetic does not matter any more at B = 1) with worse FER -> keep SPA.
