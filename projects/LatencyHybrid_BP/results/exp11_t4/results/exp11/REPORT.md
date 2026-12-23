# Experiment 11: persistent BP (one launch per decode) vs fused engine (one T4 session)



## 5G_BG1_k528_n704

Eval Eb/N0 3.5 and 3.75 dB; B=1 latency and throughput at 3.75 dB. Learned models: 

![pareto](pareto_5G_BG1_k528_n704.png)

| decoder | FER @3.5 | FER @3.75 | frame errors @3.75 | mean iters @3.75 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP(50) original | 8.74e-04 | 1.53e-04 | 160 | 6.28 | 4.298 | 4.088 | 5.965 | 7.642 | 6,872 | 36,592 | 41,502 |
| Fused SPA(50) check/10 | 8.58e-04 | 1.61e-04 | 169 | 6.28 | 0.332 | 0.316 | 0.400 | 0.605 | 44,779 | 45,550 | 46,300 |
| Persistent flood SPA(50) | 8.58e-04 | 1.59e-04 | 167 | 6.28 | 0.526 | 0.501 | 0.720 | 0.880 | 67,915 | 127,030 | 129,267 |
| Runner layered SPA(25) | 7.86e-04 | 1.59e-04 | 167 | 3.35 | 3.955 | 3.828 | 3.955 | 7.617 | 6,711 | 33,677 | 26,959 |
| Persistent layered SPA(15) | 1.47e-03 | 3.11e-04 | 326 | 3.35 | 0.301 | 0.285 | 0.395 | 0.495 | 139,446 | 437,997 | 346,767 |
| Persistent layered SPA(25) | 7.82e-04 | 1.57e-04 | 165 | 3.35 | 0.305 | 0.293 | 0.393 | 0.508 | 139,291 | 482,519 | 345,318 |
| Persistent layered SPA(50) | 4.20e-04 | 8.49e-05 | 89 | 3.36 | 0.306 | 0.293 | 0.402 | 0.495 | 138,151 | 484,489 | 327,295 |

Per-iteration latency at B=1 (frames that never converge): BP(50) original: 621.3 us; Fused SPA(50) check/10: 14.0 us; Persistent flood SPA(50): 65.1 us; Runner layered SPA(25): 857.8 us; Persistent layered SPA(15): 60.2 us; Persistent layered SPA(25): 56.8 us; Persistent layered SPA(50): 54.7 us

Validation: persistent flood vs Runner flood: {'frames': 16384, 'frames_with_other_bits': 12, 'frame_errors': [16, 16], 'frames_with_other_iters': 1}; persistent layered vs Runner layered: {'frames': 16384, 'frames_with_other_bits': 14, 'frame_errors': [18, 16], 'frames_with_other_iters': 3}

## 5G_BG1_k1056_n1408

Eval Eb/N0 3.0 and 3.25 dB; B=1 latency and throughput at 3.25 dB. Learned models: 

![pareto](pareto_5G_BG1_k1056_n1408.png)

| decoder | FER @3.0 | FER @3.25 | frame errors @3.25 | mean iters @3.25 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP(50) original | 7.86e-04 | 5.63e-05 | 59 | 8.34 | 5.665 | 5.402 | 7.676 | 9.667 | 5,208 | 14,512 | 16,634 |
| Fused SPA(50) check/10 | 7.93e-04 | 5.63e-05 | 59 | 8.34 | 0.366 | 0.354 | 0.468 | 0.515 | 23,815 | 18,674 | 18,809 |
| Persistent flood SPA(50) | 7.93e-04 | 5.63e-05 | 59 | 8.34 | 1.423 | 1.356 | 1.865 | 2.415 | 22,457 | 32,315 | 33,607 |
| Runner layered SPA(25) | 7.74e-04 | 6.10e-05 | 64 | 4.47 | 4.423 | 3.969 | 7.972 | 8.237 | 6,049 | 13,387 | 13,905 |
| Persistent layered SPA(15) | 1.86e-03 | 1.69e-04 | 177 | 4.46 | 0.669 | 0.632 | 0.856 | 1.028 | 51,332 | 97,665 | 101,862 |
| Persistent layered SPA(25) | 8.01e-04 | 5.91e-05 | 62 | 4.47 | 0.667 | 0.623 | 0.860 | 1.023 | 51,556 | 96,634 | 103,078 |
| Persistent layered SPA(50) | 4.27e-04 | 2.57e-05 | 27 | 4.47 | 0.663 | 0.617 | 0.852 | 1.024 | 51,350 | 97,619 | 103,182 |

Per-iteration latency at B=1 (frames that never converge): BP(50) original: 627.3 us; Fused SPA(50) check/10: 15.9 us; Persistent flood SPA(50): 156.1 us; Runner layered SPA(25): 880.4 us; Persistent layered SPA(15): 129.0 us; Persistent layered SPA(25): 125.3 us; Persistent layered SPA(50): 123.2 us

Validation: persistent flood vs Runner flood: {'frames': 16384, 'frames_with_other_bits': 2, 'frame_errors': [9, 9], 'frames_with_other_iters': 1}; persistent layered vs Runner layered: {'frames': 16384, 'frames_with_other_bits': 3, 'frame_errors': [11, 11], 'frames_with_other_iters': 1}

## 5G_BG2_k128_n256

Eval Eb/N0 3.0 and 3.5 dB; B=1 latency and throughput at 3.5 dB. Learned models: 

![pareto](pareto_5G_BG2_k128_n256.png)

| decoder | FER @3.0 | FER @3.5 | frame errors @3.5 | mean iters @3.5 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP(50) original | 1.28e-03 | 1.06e-04 | 111 | 4.90 | 3.418 | 3.338 | 5.043 | 6.167 | 10,593 | 73,469 | 78,867 |
| Fused SPA(50) check/10 | 1.27e-03 | 1.07e-04 | 112 | 4.90 | 0.329 | 0.316 | 0.387 | 0.464 | 81,990 | 85,898 | 84,751 |
| Persistent flood SPA(50) | 1.28e-03 | 1.07e-04 | 112 | 4.90 | 0.184 | 0.180 | 0.227 | 0.314 | 291,035 | 1,134,263 | 996,616 |
| Runner layered SPA(25) | 1.11e-03 | 9.92e-05 | 104 | 2.86 | 3.021 | 2.949 | 3.073 | 3.329 | 18,028 | 95,088 | 95,619 |
| Persistent layered SPA(15) | 1.90e-03 | 1.95e-04 | 204 | 2.86 | 0.150 | 0.143 | 0.191 | 0.247 | 420,925 | 2,286,444 | 2,938,287 |
| Persistent layered SPA(25) | 1.10e-03 | 9.73e-05 | 102 | 2.86 | 0.148 | 0.138 | 0.185 | 0.330 | 419,352 | 2,258,559 | 2,950,290 |
| Persistent layered SPA(50) | 6.45e-04 | 5.05e-05 | 53 | 2.86 | 0.146 | 0.139 | 0.179 | 0.225 | 407,386 | 2,143,282 | 2,773,034 |

Per-iteration latency at B=1 (frames that never converge): BP(50) original: 627.6 us; Fused SPA(50) check/10: 13.9 us; Persistent flood SPA(50): 14.8 us; Runner layered SPA(25): 652.9 us; Persistent layered SPA(15): 19.2 us; Persistent layered SPA(25): 16.1 us; Persistent layered SPA(50): 14.7 us

Validation: persistent flood vs Runner flood: {'frames': 16384, 'frames_with_other_bits': 12, 'frame_errors': [24, 24], 'frames_with_other_iters': 2}; persistent layered vs Runner layered: {'frames': 16384, 'frames_with_other_bits': 9, 'frame_errors': [18, 18], 'frames_with_other_iters': 3}
