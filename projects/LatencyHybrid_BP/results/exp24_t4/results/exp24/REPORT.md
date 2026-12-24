# Experiment 18: FER curves and B = 1 latency vs Eb/N0 (T4, one session per code)



FER: frames until >= 300 frame errors or 4194304 frames (1048576 for the SGT rows); latency: B = 1 mean / p99 over 1000 frames at every point.



## 5G_BG1_k528_n704

FER (frame errors / frames):

| decoder | 3.25 dB | 3.5 dB |
|---|---|---|
| Layered BP(200) | 1.35e-03 (305/225280) | 2.14e-04 (300/1400832) |
| Random tilt K=4, 2 rounds | 1.07e-03 (301/282624) | 1.42e-04 (301/2121728) |
| Random gauss 0.3 K=4, 2 rounds | 9.36e-04 (303/323584) | 1.31e-04 (300/2297856) |
| Random gauss 0.6 K=4, 2 rounds | 1.02e-03 (301/294912) | 1.26e-04 (300/2387968) |
| Random tilt K=16, 2 rounds | 1.16e-03 (301/259072) | 1.55e-04 (300/1934336) |
| Random gauss 0.3 K=16, 2 rounds | 1.06e-03 (300/282624) | 1.41e-04 (300/2129920) |

B = 1 mean / p99 ms:

| decoder | 3.25 dB | 3.5 dB |
|---|---|---|
| Layered BP(200) | 0.096 / 0.161 | 0.087 / 0.152 |
| Random tilt K=4, 2 rounds | 0.133 / 0.239 | 0.122 / 0.199 |
| Random gauss 0.3 K=4, 2 rounds | 0.131 / 0.217 | 0.123 / 0.197 |
| Random gauss 0.6 K=4, 2 rounds | 0.131 / 0.207 | 0.123 / 0.198 |
| Random tilt K=16, 2 rounds | 0.131 / 0.212 | 0.122 / 0.202 |
| Random gauss 0.3 K=16, 2 rounds | 0.130 / 0.192 | 0.121 / 0.200 |

## 5G_BG1_k1056_n1408

FER (frame errors / frames):

| decoder | 2.75 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 4.20e-03 (310/73728) | 2.35e-04 (300/1277952) |
| Random tilt K=4, 2 rounds | 4.10e-03 (302/73728) | 2.28e-04 (300/1314816) |
| Random gauss 0.3 K=4, 2 rounds | 4.00e-03 (311/77824) | 2.09e-04 (300/1433600) |
| Random gauss 0.6 K=4, 2 rounds | 4.07e-03 (300/73728) | 2.15e-04 (302/1404928) |
| Random tilt K=16, 2 rounds | 3.77e-03 (301/79872) | 2.20e-04 (300/1364992) |
| Random gauss 0.3 K=16, 2 rounds | 3.85e-03 (300/77824) | 2.10e-04 (300/1425408) |

B = 1 mean / p99 ms:

| decoder | 2.75 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 0.313 / 0.955 | 0.227 / 0.416 |
| Random tilt K=4, 2 rounds | 0.336 / 1.597 | 0.262 / 0.453 |
| Random gauss 0.3 K=4, 2 rounds | 0.335 / 1.548 | 0.262 / 0.449 |
| Random gauss 0.6 K=4, 2 rounds | 0.350 / 1.617 | 0.260 / 0.453 |
| Random tilt K=16, 2 rounds | 0.336 / 1.749 | 0.264 / 0.455 |
| Random gauss 0.3 K=16, 2 rounds | 0.334 / 1.697 | 0.261 / 0.453 |

## 5G_BG2_k128_n256

FER (frame errors / frames):

| decoder | 2.5 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 3.51e-03 (302/86016) | 2.90e-04 (304/1048576) |
| Random tilt K=4, 2 rounds | 3.35e-03 (316/94208) | 2.53e-04 (300/1183744) |
| Random gauss 0.3 K=4, 2 rounds | 3.33e-03 (314/94208) | 2.76e-04 (300/1085440) |
| Random gauss 0.6 K=4, 2 rounds | 3.31e-03 (312/94208) | 2.69e-04 (300/1114112) |
| Random tilt K=16, 2 rounds | 3.27e-03 (301/92160) | 2.46e-04 (301/1223680) |
| Random gauss 0.3 K=16, 2 rounds | 3.13e-03 (304/97280) | 2.31e-04 (300/1300480) |

B = 1 mean / p99 ms:

| decoder | 2.5 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 0.064 / 0.198 | 0.051 / 0.084 |
| Random tilt K=4, 2 rounds | 0.103 / 0.790 | 0.084 / 0.117 |
| Random gauss 0.3 K=4, 2 rounds | 0.102 / 0.658 | 0.085 / 0.139 |
| Random gauss 0.6 K=4, 2 rounds | 0.101 / 0.671 | 0.086 / 0.152 |
| Random tilt K=16, 2 rounds | 0.104 / 0.774 | 0.086 / 0.141 |
| Random gauss 0.3 K=16, 2 rounds | 0.100 / 0.621 | 0.106 / 0.200 |
