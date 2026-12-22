# Experiment 7: fused Triton BP vs lh.engine Runner (one T4 session)



## 5G_BG1_k528_n704

Eval Eb/N0 3.5 and 3.75 dB; B=1 latency and throughput at 3.75 dB. Learned models: 

![pareto](pareto_5G_BG1_k528_n704.png)

| decoder | FER @3.5 | FER @3.75 | frame errors @3.75 | mean iters @3.75 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP(50) original | 7.86e-04 | 1.51e-04 | 79 | 6.27 | 4.498 | 4.292 | 6.307 | 7.992 | 6,953 | 35,661 | 42,661 |
| Runner SPA(50) | 7.86e-04 | 1.49e-04 | 78 | 6.27 | 1.299 | 1.432 | 1.518 | 2.000 | 16,273 | 17,119 | 17,467 |
| Fused SPA(50) check/5 | 7.78e-04 | 1.54e-04 | 81 | 6.27 | 0.402 | 0.405 | 0.476 | 0.536 | 41,337 | 48,103 | 47,365 |
| Fused SPA(50) check/10 | 7.78e-04 | 1.54e-04 | 81 | 6.27 | 0.335 | 0.326 | 0.373 | 0.436 | 44,938 | 48,879 | 49,383 |
| Fused SPA(50) check/25 | 7.78e-04 | 1.56e-04 | 82 | 6.27 | 0.381 | 0.378 | 0.423 | 0.470 | 44,891 | 41,201 | 40,743 |
| Runner NMS(50) | 1.05e-03 | 1.81e-04 | 95 | 6.55 | 1.358 | 1.455 | 1.537 | 2.062 | 19,535 | 17,933 | 18,161 |
| Fused NMS(50) check/5 | 1.06e-03 | 1.79e-04 | 94 | 6.55 | 0.409 | 0.412 | 0.488 | 0.573 | 48,552 | 45,725 | 45,537 |

Per-iteration latency at B=1 (frames that never converge): BP(50) original: 645.3 us; Runner SPA(50): 121.5 us; Fused SPA(50) check/5: 20.6 us; Fused SPA(50) check/10: 14.0 us; Fused SPA(50) check/25: 10.4 us; Runner NMS(50): 122.4 us; Fused NMS(50) check/5: 20.5 us

Validation: triton vs emulation (SPA): {'frames': 16384, 'frames_with_other_bits': 11, 'frame_errors': [16, 16], 'frames_with_other_iters': 1}; fused vs Runner (SPA): {'frames': 16384, 'frames_with_other_bits': 11, 'frame_errors': [16, 16], 'frames_with_other_iters': 1}; fused vs Runner (NMS): {'frames': 16384, 'frames_with_other_bits': 13, 'frame_errors': [19, 18], 'frames_with_other_iters': 3}

## 5G_BG1_k1056_n1408

Eval Eb/N0 3.0 and 3.25 dB; B=1 latency and throughput at 3.25 dB. Learned models: 

![pareto](pareto_5G_BG1_k1056_n1408.png)

| decoder | FER @3.0 | FER @3.25 | frame errors @3.25 | mean iters @3.25 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP(50) original | 7.40e-04 | 5.91e-05 | 31 | 8.34 | 5.993 | 5.730 | 8.241 | 10.087 | 5,030 | 14,611 | 17,068 |
| Runner SPA(50) | 7.40e-04 | 5.91e-05 | 31 | 8.34 | 1.573 | 1.500 | 2.108 | 2.257 | 8,360 | 7,960 | 8,083 |
| Fused SPA(50) check/5 | 7.40e-04 | 5.72e-05 | 30 | 8.34 | 0.436 | 0.421 | 0.518 | 0.604 | 22,093 | 18,923 | 19,156 |
| Fused SPA(50) check/10 | 7.40e-04 | 5.72e-05 | 30 | 8.34 | 0.371 | 0.358 | 0.475 | 0.573 | 24,335 | 19,749 | 19,852 |
| Fused SPA(50) check/25 | 7.40e-04 | 5.72e-05 | 30 | 8.34 | 0.405 | 0.401 | 0.443 | 0.489 | 20,199 | 16,898 | 17,021 |
| Runner NMS(50) | 1.72e-03 | 9.16e-05 | 48 | 9.01 | 1.668 | 1.542 | 2.189 | 2.788 | 7,439 | 7,932 | 8,029 |
| Fused NMS(50) check/5 | 1.72e-03 | 9.16e-05 | 48 | 9.01 | 0.448 | 0.431 | 0.549 | 0.612 | 18,194 | 17,566 | 17,635 |

Per-iteration latency at B=1 (frames that never converge): BP(50) original: 651.2 us; Runner SPA(50): 127.2 us; Fused SPA(50) check/5: 22.0 us; Fused SPA(50) check/10: 15.6 us; Fused SPA(50) check/25: 12.3 us; Runner NMS(50): 131.6 us; Fused NMS(50) check/5: 22.2 us

Validation: triton vs emulation (SPA): {'frames': 16384, 'frames_with_other_bits': 1, 'frame_errors': [9, 9], 'frames_with_other_iters': 1}; fused vs Runner (SPA): {'frames': 16384, 'frames_with_other_bits': 3, 'frame_errors': [9, 9], 'frames_with_other_iters': 1}; fused vs Runner (NMS): {'frames': 16384, 'frames_with_other_bits': 18, 'frame_errors': [26, 26], 'frames_with_other_iters': 2}

## 5G_BG2_k128_n256

Eval Eb/N0 3.0 and 3.5 dB; B=1 latency and throughput at 3.5 dB. Learned models: 

![pareto](pareto_5G_BG2_k128_n256.png)

| decoder | FER @3.0 | FER @3.5 | frame errors @3.5 | mean iters @3.5 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP(50) original | 1.35e-03 | 1.13e-04 | 59 | 4.90 | 3.535 | 3.484 | 5.027 | 6.215 | 10,381 | 73,444 | 76,437 |
| Runner SPA(50) | 1.35e-03 | 1.13e-04 | 59 | 4.90 | 0.991 | 0.839 | 1.413 | 1.493 | 31,354 | 93,574 | 76,560 |
| Fused SPA(50) check/5 | 1.35e-03 | 1.14e-04 | 60 | 4.90 | 0.350 | 0.327 | 0.444 | 0.575 | 61,999 | 96,426 | 93,289 |
| Fused SPA(50) check/10 | 1.35e-03 | 1.14e-04 | 60 | 4.90 | 0.336 | 0.327 | 0.383 | 0.517 | 81,379 | 88,676 | 88,234 |
| Fused SPA(50) check/25 | 1.35e-03 | 1.14e-04 | 60 | 4.90 | 0.361 | 0.356 | 0.402 | 0.451 | 64,583 | 70,208 | 69,406 |
| Runner NMS(50) | 1.79e-03 | 1.28e-04 | 67 | 5.17 | 1.046 | 0.855 | 1.437 | 1.509 | 30,829 | 83,921 | 82,123 |
| Fused NMS(50) check/5 | 1.78e-03 | 1.28e-04 | 67 | 5.17 | 0.363 | 0.341 | 0.449 | 0.508 | 62,847 | 98,842 | 98,364 |

Per-iteration latency at B=1 (frames that never converge): BP(50) original: 655.8 us; Runner SPA(50): 114.4 us; Fused SPA(50) check/5: 19.9 us; Fused SPA(50) check/10: 14.0 us; Fused SPA(50) check/25: 9.5 us; Runner NMS(50): 118.3 us; Fused NMS(50) check/5: 20.0 us

Validation: triton vs emulation (SPA): {'frames': 16384, 'frames_with_other_bits': 14, 'frame_errors': [24, 24], 'frames_with_other_iters': 1}; fused vs Runner (SPA): {'frames': 16384, 'frames_with_other_bits': 11, 'frame_errors': [24, 24], 'frames_with_other_iters': 1}; fused vs Runner (NMS): {'frames': 16384, 'frames_with_other_bits': 13, 'frame_errors': [32, 32], 'frames_with_other_iters': 0}
