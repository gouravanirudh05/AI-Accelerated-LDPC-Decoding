# Experiment 18: FER curves and B = 1 latency vs Eb/N0 (T4, one session per code)



FER: frames until >= 300 frame errors or 4194304 frames (1048576 for the SGT rows); latency: B = 1 mean / p99 over 1000 frames at every point.



## 5G_BG1_k528_n704

FER (frame errors / frames):

| decoder | 3.25 dB | 3.5 dB |
|---|---|---|
| Layered BP(200) | 1.35e-03 (305/225280) | 2.14e-04 (300/1400832) |
| Gauss 0.3 K=16 (baseline) | 5.23e-04 (302/577536) | 5.56e-05 (233/4194304) |
| NoiseNet untrained K=16 (= baseline) | 5.18e-04 (301/581632) | 5.56e-05 (233/4194304) |
| NoiseNet trained K=16 | 5.31e-04 (300/565248) | 5.72e-05 (240/4194304) |
| Gauss 0.3 K=4 | 8.10e-04 (302/372736) | 1.07e-04 (300/2805760) |
| NoiseNet trained K=4 | 8.60e-04 (303/352256) | 1.01e-04 (300/2969600) |

B = 1 mean / p99 ms:

| decoder | 3.25 dB | 3.5 dB |
|---|---|---|
| Layered BP(200) | 0.095 / 0.153 | 0.086 / 0.162 |
| Gauss 0.3 K=16 (baseline) | 0.128 / 0.206 | 0.121 / 0.212 |
| NoiseNet untrained K=16 (= baseline) | 0.128 / 0.192 | 0.122 / 0.198 |
| NoiseNet trained K=16 | 0.130 / 0.196 | 0.128 / 0.224 |
| Gauss 0.3 K=4 | 0.130 / 0.197 | 0.124 / 0.210 |
| NoiseNet trained K=4 | 0.134 / 0.222 | 0.125 / 0.220 |

## 5G_BG1_k1056_n1408

FER (frame errors / frames):

| decoder | 2.75 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 4.20e-03 (310/73728) | 2.35e-04 (300/1277952) |
| Gauss 0.3 K=16 (baseline) | 3.04e-03 (311/102400) | 1.31e-04 (300/2293760) |
| NoiseNet untrained K=16 (= baseline) | 3.07e-03 (314/102400) | 1.31e-04 (300/2297856) |
| NoiseNet trained K=16 | 3.04e-03 (311/102400) | 1.40e-04 (300/2146304) |
| Gauss 0.3 K=4 | 3.75e-03 (307/81920) | 1.96e-04 (300/1531904) |
| NoiseNet trained K=4 | 3.88e-03 (302/77824) | 2.04e-04 (301/1474560) |

B = 1 mean / p99 ms:

| decoder | 2.75 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 0.312 / 0.945 | 0.227 / 0.422 |
| Gauss 0.3 K=16 (baseline) | 0.336 / 1.822 | 0.262 / 0.460 |
| NoiseNet untrained K=16 (= baseline) | 0.350 / 2.495 | 0.262 / 0.450 |
| NoiseNet trained K=16 | 0.350 / 2.486 | 0.262 / 0.450 |
| Gauss 0.3 K=4 | 0.335 / 1.626 | 0.259 / 0.447 |
| NoiseNet trained K=4 | 0.350 / 2.378 | 0.262 / 0.453 |

## 5G_BG2_k128_n256

FER (frame errors / frames):

| decoder | 2.5 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 3.51e-03 (302/86016) | 2.90e-04 (304/1048576) |
| Gauss 0.3 K=16 (baseline) | 2.25e-03 (304/135168) | 1.59e-04 (300/1884160) |
| NoiseNet untrained K=16 (= baseline) | 2.17e-03 (302/139264) | 1.59e-04 (300/1888256) |
| NoiseNet trained K=16 | 2.26e-03 (306/135168) | 1.68e-04 (300/1785856) |
| Gauss 0.3 K=4 | 3.08e-03 (315/102400) | 2.32e-04 (301/1298432) |
| NoiseNet trained K=4 | 3.17e-03 (312/98304) | 2.29e-04 (302/1318912) |

B = 1 mean / p99 ms:

| decoder | 2.5 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 0.065 / 0.196 | 0.051 / 0.084 |
| Gauss 0.3 K=16 (baseline) | 0.103 / 0.732 | 0.086 / 0.146 |
| NoiseNet untrained K=16 (= baseline) | 0.107 / 1.160 | 0.088 / 0.160 |
| NoiseNet trained K=16 | 0.108 / 1.137 | 0.084 / 0.121 |
| Gauss 0.3 K=4 | 0.104 / 0.696 | 0.084 / 0.126 |
| NoiseNet trained K=4 | 0.107 / 1.107 | 0.085 / 0.134 |
