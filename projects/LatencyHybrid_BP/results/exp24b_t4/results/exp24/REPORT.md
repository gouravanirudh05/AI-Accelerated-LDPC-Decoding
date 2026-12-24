# Experiment 18: FER curves and B = 1 latency vs Eb/N0 (T4, one session per code)



FER: frames until >= 300 frame errors or 4194304 frames (1048576 for the SGT rows); latency: B = 1 mean / p99 over 1000 frames at every point.



## 5G_BG1_k528_n704

FER (frame errors / frames):

| decoder | 3.25 dB | 3.5 dB |
|---|---|---|
| Layered BP(200) | 1.35e-03 (305/225280) | 2.14e-04 (300/1400832) |
| Learned (GNN) K=4, 2 rounds | 1.25e-03 (302/241664) | 2.01e-04 (300/1490944) |
| Learned K=4, 2 rounds, model trained on n1408 | 1.25e-03 (303/241664) | 2.00e-04 (300/1503232) |

B = 1 mean / p99 ms:

| decoder | 3.25 dB | 3.5 dB |
|---|---|---|
| Layered BP(200) | 0.093 / 0.157 | 0.086 / 0.162 |
| Learned (GNN) K=4, 2 rounds | 0.128 / 0.213 | 0.120 / 0.206 |
| Learned K=4, 2 rounds, model trained on n1408 | 0.127 / 0.196 | 0.120 / 0.208 |

## 5G_BG1_k1056_n1408

FER (frame errors / frames):

| decoder | 2.75 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 4.20e-03 (310/73728) | 2.35e-04 (300/1277952) |
| Learned (GNN) K=4, 2 rounds | 3.93e-03 (306/77824) | 2.03e-04 (300/1474560) |
| Learned K=4, 2 rounds, model trained on n704 | 4.00e-03 (311/77824) | 2.05e-04 (301/1466368) |

B = 1 mean / p99 ms:

| decoder | 2.75 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 0.313 / 0.951 | 0.227 / 0.422 |
| Learned (GNN) K=4, 2 rounds | 0.350 / 2.376 | 0.260 / 0.448 |
| Learned K=4, 2 rounds, model trained on n704 | 0.342 / 2.424 | 0.262 / 0.474 |

## 5G_BG2_k128_n256

FER (frame errors / frames):

| decoder | 2.5 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 3.51e-03 (302/86016) | 2.90e-04 (304/1048576) |
| Learned (GNN) K=4, 2 rounds | 3.13e-03 (308/98304) | 2.57e-04 (300/1167360) |

B = 1 mean / p99 ms:

| decoder | 2.5 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 0.064 / 0.195 | 0.050 / 0.091 |
| Learned (GNN) K=4, 2 rounds | 0.104 / 1.164 | 0.082 / 0.129 |
