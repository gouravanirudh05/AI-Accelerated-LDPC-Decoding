# Experiment 2: BP + learned prior offsets, messages kept (base spa, groups 1, schedule 20+4x5)



All rows early-stopping, lh.engine.Runner, one T4 session, same frames for every row.



## 5G_BG1_k528_n704

Eval Eb/N0 3.5 and 3.75 dB; B=1 latency and throughput at 3.75 dB. Hand PriorTilt {'theta': 1.0, 'pi': 0.4, 'c1': 0.5, 'c2': 0.5}. Learned models: PT pooled: 8417 params, trained 15.0 min (5514 steps); PT local: 3665 params, trained 15.0 min (5808 steps); PT restart: 8417 params, trained 15.0 min (5550 steps)

![pareto](pareto_5G_BG1_k528_n704.png)

| decoder | FER @3.5 | FER @3.75 | frame errors @3.75 | mean iters @3.75 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP spa (20) | 2.93e-03 | 5.32e-04 | 109 | 6.27 | 1.362 | 1.434 | 1.586 | 2.041 | 16,356 | 16,753 | 17,462 |
| BP spa (40) | 1.15e-03 | 1.56e-04 | 32 | 6.27 | 1.373 | 1.437 | 1.559 | 2.050 | 16,345 | 16,740 | 17,174 |
| BP spa (50) | 8.54e-04 | 1.07e-04 | 22 | 6.27 | 1.358 | 1.429 | 1.536 | 2.009 | 16,146 | 16,726 | 17,081 |
| PriorTilt hand (20+4x5) | 2.73e-03 | 4.98e-04 | 102 | 6.28 | 1.581 | 1.662 | 1.803 | 2.348 | 14,481 | 16,068 | 16,423 |
| PT-learned pooled (20+4x5) | 1.10e-03 | 1.12e-04 | 23 | 6.27 | 1.592 | 1.679 | 1.791 | 2.406 | 14,313 | 16,048 | 16,356 |
| PT-learned local (20+4x5) | 1.15e-03 | 1.17e-04 | 24 | 6.27 | 1.591 | 1.683 | 1.769 | 2.367 | 14,348 | 16,059 | 16,359 |
| PT-learned restart (20+4x5) | 1.44e-03 | 1.95e-04 | 40 | 6.27 | 1.606 | 1.692 | 1.808 | 2.424 | 14,355 | 16,041 | 16,340 |
| PT-learned pooled (20+6x5) | 9.03e-04 | 7.81e-05 | 16 | 6.27 | 1.573 | 1.660 | 1.763 | 2.348 | 14,497 | 16,065 | 16,346 |

## 5G_BG1_k1056_n1408

Eval Eb/N0 3.0 and 3.25 dB; B=1 latency and throughput at 3.25 dB. Hand PriorTilt {'theta': 1.0, 'pi': 0.4, 'c1': 1.0, 'c2': 0.5}. Learned models: PT pooled: 8417 params, trained 15.1 min (4101 steps); PT local: 3665 params, trained 15.0 min (4301 steps); PT restart: 8417 params, trained 15.1 min (4101 steps)

![pareto](pareto_5G_BG1_k1056_n1408.png)

| decoder | FER @3.0 | FER @3.25 | frame errors @3.25 | mean iters @3.25 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP spa (20) | 6.10e-03 | 4.83e-04 | 99 | 8.33 | 1.584 | 1.493 | 2.100 | 2.364 | 8,411 | 8,079 | 8,137 |
| BP spa (40) | 1.10e-03 | 4.88e-05 | 10 | 8.33 | 1.589 | 1.499 | 2.124 | 2.204 | 8,315 | 8,006 | 8,082 |
| BP spa (50) | 7.81e-04 | 4.39e-05 | 9 | 8.34 | 1.585 | 1.493 | 2.117 | 2.205 | 8,222 | 8,008 | 8,079 |
| PriorTilt hand (20+4x5) | 5.88e-03 | 4.54e-04 | 93 | 8.34 | 1.831 | 1.730 | 2.428 | 2.554 | 7,576 | 7,489 | 7,754 |
| PT-learned pooled (20+4x5) | 1.15e-03 | 5.37e-05 | 11 | 8.33 | 1.822 | 1.724 | 2.405 | 2.526 | 7,675 | 7,634 | 7,733 |
| PT-learned local (20+4x5) | 1.15e-03 | 5.37e-05 | 11 | 8.33 | 1.839 | 1.737 | 2.421 | 2.553 | 7,658 | 7,649 | 7,747 |
| PT-learned restart (20+4x5) | 1.66e-03 | 1.12e-04 | 23 | 8.34 | 1.835 | 1.735 | 2.418 | 2.547 | 7,690 | 7,552 | 7,769 |
| PT-learned pooled (20+6x5) | 9.77e-04 | 4.39e-05 | 9 | 8.34 | 1.840 | 1.737 | 2.432 | 2.561 | 7,684 | 7,628 | 7,701 |

## 5G_BG2_k128_n256

Eval Eb/N0 3.0 and 3.5 dB; B=1 latency and throughput at 3.5 dB. Hand PriorTilt {'theta': 1.0, 'pi': 0.4, 'c1': 1.0, 'c2': 0.5}. Learned models: PT pooled: 8305 params, trained 15.0 min (11233 steps); PT local: 3553 params, trained 15.0 min (12636 steps); PT restart: 8305 params, trained 15.0 min (11281 steps)

![pareto](pareto_5G_BG2_k128_n256.png)

| decoder | FER @3.0 | FER @3.5 | frame errors @3.5 | mean iters @3.5 | B=1 mean ms | B=1 median | B=1 p95 | B=1 p99 | B=64 cw/s | B=1024 cw/s | B=4096 cw/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BP spa (20) | 3.20e-03 | 3.76e-04 | 77 | 4.90 | 1.020 | 0.832 | 1.422 | 1.950 | 23,927 | 75,334 | 98,795 |
| BP spa (40) | 1.39e-03 | 1.37e-04 | 28 | 4.90 | 1.021 | 0.839 | 1.419 | 1.940 | 23,836 | 62,582 | 91,617 |
| BP spa (50) | 1.03e-03 | 1.12e-04 | 23 | 4.90 | 1.015 | 0.837 | 1.434 | 1.927 | 23,731 | 58,057 | 88,589 |
| PriorTilt hand (20+4x5) | 3.15e-03 | 3.71e-04 | 76 | 4.90 | 1.202 | 0.995 | 1.661 | 2.240 | 19,722 | 55,085 | 83,991 |
| PT-learned pooled (20+4x5) | 1.42e-03 | 1.22e-04 | 25 | 4.90 | 1.204 | 0.997 | 1.656 | 2.260 | 19,577 | 52,704 | 82,517 |
| PT-learned local (20+4x5) | 1.39e-03 | 1.22e-04 | 25 | 4.90 | 1.210 | 1.011 | 1.666 | 2.269 | 19,747 | 54,663 | 84,533 |
| PT-learned restart (20+4x5) | 1.51e-03 | 1.46e-04 | 30 | 4.90 | 1.214 | 1.004 | 1.677 | 2.286 | 19,839 | 53,135 | 83,833 |
| PT-learned pooled (20+6x5) | 1.22e-03 | 9.28e-05 | 19 | 4.90 | 1.206 | 0.997 | 1.658 | 2.261 | 19,800 | 49,795 | 81,916 |
