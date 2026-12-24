# Experiment 18: FER curves and B = 1 latency vs Eb/N0 (T4, one session per code)



FER: frames until >= 300 frame errors or 4194304 frames (1048576 for the SGT rows); latency: B = 1 mean / p99 over 1000 frames at every point.



## 5G_BG1_k528_n704

FER (frame errors / frames):

| decoder | 3.25 dB | 3.5 dB |
|---|---|---|
| Layered BP(200) | 1.35e-03 (305/225280) | 2.14e-04 (300/1400832) |
| Gauss 0.3 K=16, 2 rounds, cleared | 5.23e-04 (302/577536) | 5.56e-05 (233/4194304) |
| Gauss 0.3 K=32, 2 rounds, cleared | 4.48e-04 (301/671744) | 4.36e-05 (183/4194304) |
| Gauss 0.3 K=64, 2 rounds, cleared | 4.00e-04 (300/749568) | 3.74e-05 (157/4194304) |
| Gauss 0.45 K=16, 2 rounds, cleared | 5.35e-04 (300/561152) | 5.67e-05 (238/4194304) |
| Gauss 0.45 K=32, 2 rounds, cleared | 4.64e-04 (300/647168) | 4.60e-05 (193/4194304) |
| Gauss 0.45 K=64, 2 rounds, cleared | 4.14e-04 (300/724992) | 4.08e-05 (171/4194304) |
| Gauss 0.3 K=16, 1 round, cleared | 5.50e-04 (302/548864) | 6.01e-05 (252/4194304) |
| Gauss 0.3 K=16, 3 rounds, cleared | 5.25e-04 (303/577536) | 5.77e-05 (242/4194304) |

B = 1 mean / p99 ms:

| decoder | 3.25 dB | 3.5 dB |
|---|---|---|
| Layered BP(200) | 0.094 / 0.159 | 0.087 / 0.159 |
| Gauss 0.3 K=16, 2 rounds, cleared | 0.132 / 0.224 | 0.124 / 0.198 |
| Gauss 0.3 K=32, 2 rounds, cleared | 0.134 / 0.203 | 0.127 / 0.240 |
| Gauss 0.3 K=64, 2 rounds, cleared | 0.137 / 0.208 | 0.128 / 0.204 |
| Gauss 0.45 K=16, 2 rounds, cleared | 0.136 / 0.208 | 0.127 / 0.205 |
| Gauss 0.45 K=32, 2 rounds, cleared | 0.136 / 0.223 | 0.126 / 0.199 |
| Gauss 0.45 K=64, 2 rounds, cleared | 0.137 / 0.231 | 0.126 / 0.204 |
| Gauss 0.3 K=16, 1 round, cleared | 0.135 / 0.219 | 0.127 / 0.214 |
| Gauss 0.3 K=16, 3 rounds, cleared | 0.135 / 0.208 | 0.129 / 0.215 |

## 5G_BG1_k1056_n1408

FER (frame errors / frames):

| decoder | 2.75 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 4.20e-03 (310/73728) | 2.35e-04 (300/1277952) |
| Gauss 0.3 K=16, 2 rounds, cleared | 3.04e-03 (311/102400) | 1.31e-04 (300/2293760) |
| Gauss 0.3 K=32, 2 rounds, cleared | 2.74e-03 (303/110592) | 1.09e-04 (301/2772992) |
| Gauss 0.3 K=64, 2 rounds, cleared | 2.51e-03 (308/122880) | 9.17e-05 (300/3272704) |
| Gauss 0.45 K=16, 2 rounds, cleared | 3.03e-03 (310/102400) | 1.35e-04 (301/2232320) |
| Gauss 0.45 K=32, 2 rounds, cleared | 2.71e-03 (300/110592) | 1.14e-04 (300/2621440) |
| Gauss 0.45 K=64, 2 rounds, cleared | 2.54e-03 (312/122880) | 9.61e-05 (300/3121152) |
| Gauss 0.3 K=16, 1 round, cleared | 3.04e-03 (311/102400) | 1.32e-04 (300/2269184) |
| Gauss 0.3 K=16, 3 rounds, cleared | 2.97e-03 (304/102400) | 1.35e-04 (300/2228224) |

B = 1 mean / p99 ms:

| decoder | 2.75 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 0.313 / 0.948 | 0.228 / 0.419 |
| Gauss 0.3 K=16, 2 rounds, cleared | 0.335 / 1.810 | 0.264 / 0.468 |
| Gauss 0.3 K=32, 2 rounds, cleared | 0.353 / 2.185 | 0.266 / 0.453 |
| Gauss 0.3 K=64, 2 rounds, cleared | 0.386 / 2.926 | 0.273 / 0.456 |
| Gauss 0.45 K=16, 2 rounds, cleared | 0.339 / 1.816 | 0.261 / 0.455 |
| Gauss 0.45 K=32, 2 rounds, cleared | 0.350 / 2.151 | 0.266 / 0.459 |
| Gauss 0.45 K=64, 2 rounds, cleared | 0.381 / 2.965 | 0.273 / 0.458 |
| Gauss 0.3 K=16, 1 round, cleared | 0.334 / 1.562 | 0.266 / 0.462 |
| Gauss 0.3 K=16, 3 rounds, cleared | 0.338 / 2.077 | 0.264 / 0.454 |

## 5G_BG2_k128_n256

FER (frame errors / frames):

| decoder | 2.5 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 3.51e-03 (302/86016) | 2.90e-04 (304/1048576) |
| Gauss 0.3 K=16, 2 rounds, cleared | 2.25e-03 (304/135168) | 1.60e-04 (301/1884160) |
| Gauss 0.3 K=32, 2 rounds, cleared | 1.80e-03 (303/167936) | 1.40e-04 (300/2142208) |
| Gauss 0.3 K=64, 2 rounds, cleared | 1.60e-03 (302/188416) | 1.16e-04 (300/2580480) |
| Gauss 0.45 K=16, 2 rounds, cleared | 2.26e-03 (305/135168) | 1.68e-04 (300/1785856) |
| Gauss 0.45 K=32, 2 rounds, cleared | 2.03e-03 (300/147456) | 1.38e-04 (300/2166784) |
| Gauss 0.45 K=64, 2 rounds, cleared | 1.68e-03 (302/180224) | 1.23e-04 (300/2433024) |
| Gauss 0.3 K=16, 1 round, cleared | 2.10e-03 (301/143360) | 1.59e-04 (300/1888256) |
| Gauss 0.3 K=16, 3 rounds, cleared | 2.18e-03 (303/139264) | 1.59e-04 (300/1888256) |

B = 1 mean / p99 ms:

| decoder | 2.5 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 0.064 / 0.194 | 0.051 / 0.084 |
| Gauss 0.3 K=16, 2 rounds, cleared | 0.107 / 0.744 | 0.089 / 0.145 |
| Gauss 0.3 K=32, 2 rounds, cleared | 0.106 / 0.700 | 0.090 / 0.124 |
| Gauss 0.3 K=64, 2 rounds, cleared | 0.108 / 0.802 | 0.089 / 0.127 |
| Gauss 0.45 K=16, 2 rounds, cleared | 0.103 / 0.771 | 0.087 / 0.126 |
| Gauss 0.45 K=32, 2 rounds, cleared | 0.107 / 0.730 | 0.091 / 0.170 |
| Gauss 0.45 K=64, 2 rounds, cleared | 0.106 / 0.804 | 0.089 / 0.130 |
| Gauss 0.3 K=16, 1 round, cleared | 0.100 / 0.584 | 0.090 / 0.152 |
| Gauss 0.3 K=16, 3 rounds, cleared | 0.107 / 0.914 | 0.091 / 0.164 |
