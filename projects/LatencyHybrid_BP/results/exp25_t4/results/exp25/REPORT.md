# Experiment 18: FER curves and B = 1 latency vs Eb/N0 (T4, one session per code)



FER: frames until >= 300 frame errors or 4194304 frames (1048576 for the SGT rows); latency: B = 1 mean / p99 over 1000 frames at every point.



## 5G_BG1_k528_n704

FER (frame errors / frames):

| decoder | 3.25 dB | 3.5 dB |
|---|---|---|
| Layered BP(200) | 1.35e-03 (305/225280) | 2.14e-04 (300/1400832) |
| Learned (GNN) K=4, 2 rounds, cleared | 9.22e-04 (302/327680) | 1.49e-04 (301/2015232) |
| Gauss 0.3 K=4, 2 rounds, cleared | 8.10e-04 (302/372736) | 1.07e-04 (300/2805760) |
| Gauss 0.3 K=4, fixed draw kept | 1.71e-03 (301/176128) | 2.84e-04 (301/1060864) |
| Gauss 0.3 K=4, re-drawn every round | 1.73e-03 (305/176128) | 2.72e-04 (300/1101824) |
| Gauss 0.3 K=16, 2 rounds, cleared | 5.25e-04 (303/577536) | 5.56e-05 (233/4194304) |
| Gauss 0.3 K=16, fixed draw kept | 1.67e-03 (308/184320) | 2.49e-04 (300/1204224) |
| Gauss 0.3 K=16, re-drawn every round | 1.70e-03 (300/176128) | 2.53e-04 (301/1191936) |
| Gauss 0.6 K=4, 2 rounds, cleared | 8.42e-04 (300/356352) | 9.91e-05 (300/3026944) |
| Gauss 0.6 K=4, fixed draw kept | 1.74e-03 (300/172032) | 3.01e-04 (303/1007616) |
| Gauss 0.6 K=4, re-drawn every round | 1.74e-03 (300/172032) | 3.01e-04 (303/1007616) |
| Gauss 0.6 K=16, 2 rounds, cleared | 5.27e-04 (300/569344) | 5.67e-05 (238/4194304) |
| Gauss 0.6 K=16, fixed draw kept | 1.74e-03 (300/172032) | 3.01e-04 (303/1007616) |
| Gauss 0.6 K=16, re-drawn every round | 1.74e-03 (300/172032) | 3.01e-04 (303/1007616) |

B = 1 mean / p99 ms:

| decoder | 3.25 dB | 3.5 dB |
|---|---|---|
| Layered BP(200) | 0.097 / 0.161 | 0.087 / 0.149 |
| Learned (GNN) K=4, 2 rounds, cleared | 0.132 / 0.244 | 0.129 / 0.215 |
| Gauss 0.3 K=4, 2 rounds, cleared | 0.133 / 0.213 | 0.126 / 0.201 |
| Gauss 0.3 K=4, fixed draw kept | 0.139 / 0.205 | 0.127 / 0.211 |
| Gauss 0.3 K=4, re-drawn every round | 0.139 / 0.222 | 0.132 / 0.222 |
| Gauss 0.3 K=16, 2 rounds, cleared | 0.136 / 0.207 | 0.128 / 0.201 |
| Gauss 0.3 K=16, fixed draw kept | 0.138 / 0.246 | 0.126 / 0.203 |
| Gauss 0.3 K=16, re-drawn every round | 0.141 / 0.284 | 0.136 / 0.215 |
| Gauss 0.6 K=4, 2 rounds, cleared | 0.140 / 0.227 | 0.128 / 0.205 |
| Gauss 0.6 K=4, fixed draw kept | 0.136 / 0.199 | 0.128 / 0.201 |
| Gauss 0.6 K=4, re-drawn every round | 0.141 / 0.222 | 0.138 / 0.232 |
| Gauss 0.6 K=16, 2 rounds, cleared | 0.138 / 0.208 | 0.131 / 0.213 |
| Gauss 0.6 K=16, fixed draw kept | 0.134 / 0.216 | 0.131 / 0.222 |
| Gauss 0.6 K=16, re-drawn every round | 0.142 / 0.222 | 0.138 / 0.233 |

## 5G_BG1_k1056_n1408

FER (frame errors / frames):

| decoder | 2.75 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 4.20e-03 (310/73728) | 2.35e-04 (300/1277952) |
| Learned (GNN) K=4, 2 rounds, cleared | 3.70e-03 (318/86016) | 1.93e-04 (300/1552384) |
| Gauss 0.3 K=4, 2 rounds, cleared | 3.75e-03 (307/81920) | 1.96e-04 (300/1531904) |
| Gauss 0.3 K=4, fixed draw kept | 5.24e-03 (322/61440) | 3.12e-04 (300/962560) |
| Gauss 0.3 K=4, re-drawn every round | 5.24e-03 (322/61440) | 3.10e-04 (300/966656) |
| Gauss 0.3 K=16, 2 rounds, cleared | 3.04e-03 (311/102400) | 1.31e-04 (300/2293760) |
| Gauss 0.3 K=16, fixed draw kept | 5.22e-03 (321/61440) | 3.07e-04 (302/983040) |
| Gauss 0.3 K=16, re-drawn every round | 5.22e-03 (321/61440) | 3.06e-04 (300/978944) |
| Gauss 0.6 K=4, 2 rounds, cleared | 3.87e-03 (301/77824) | 1.96e-04 (300/1531904) |
| Gauss 0.6 K=4, fixed draw kept | 5.24e-03 (322/61440) | 3.18e-04 (300/942080) |
| Gauss 0.6 K=4, re-drawn every round | 5.24e-03 (322/61440) | 3.18e-04 (300/942080) |
| Gauss 0.6 K=16, 2 rounds, cleared | 3.05e-03 (300/98304) | 1.35e-04 (301/2232320) |
| Gauss 0.6 K=16, fixed draw kept | 5.24e-03 (322/61440) | 3.14e-04 (300/954368) |
| Gauss 0.6 K=16, re-drawn every round | 5.24e-03 (322/61440) | 3.18e-04 (300/942080) |

B = 1 mean / p99 ms:

| decoder | 2.75 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 0.312 / 0.944 | 0.230 / 0.420 |
| Learned (GNN) K=4, 2 rounds, cleared | 0.355 / 2.522 | 0.263 / 0.452 |
| Gauss 0.3 K=4, 2 rounds, cleared | 0.335 / 1.638 | 0.263 / 0.479 |
| Gauss 0.3 K=4, fixed draw kept | 0.335 / 1.419 | 0.262 / 0.454 |
| Gauss 0.3 K=4, re-drawn every round | 0.393 / 2.063 | 0.275 / 0.459 |
| Gauss 0.3 K=16, 2 rounds, cleared | 0.338 / 1.823 | 0.264 / 0.460 |
| Gauss 0.3 K=16, fixed draw kept | 0.339 / 1.543 | 0.263 / 0.449 |
| Gauss 0.3 K=16, re-drawn every round | 0.401 / 2.341 | 0.280 / 0.487 |
| Gauss 0.6 K=4, 2 rounds, cleared | 0.336 / 1.609 | 0.264 / 0.451 |
| Gauss 0.6 K=4, fixed draw kept | 0.336 / 1.423 | 0.262 / 0.451 |
| Gauss 0.6 K=4, re-drawn every round | 0.392 / 2.096 | 0.282 / 0.468 |
| Gauss 0.6 K=16, 2 rounds, cleared | 0.340 / 1.813 | 0.277 / 0.468 |
| Gauss 0.6 K=16, fixed draw kept | 0.347 / 2.222 | 0.269 / 0.476 |
| Gauss 0.6 K=16, re-drawn every round | 0.405 / 2.252 | 0.280 / 0.488 |

## 5G_BG2_k128_n256

FER (frame errors / frames):

| decoder | 2.5 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 3.51e-03 (302/86016) | 2.90e-04 (304/1048576) |
| Learned (GNN) K=4, 2 rounds, cleared | 2.94e-03 (301/102400) | 2.37e-04 (300/1265664) |
| Gauss 0.3 K=4, 2 rounds, cleared | 3.08e-03 (315/102400) | 2.32e-04 (300/1294336) |
| Gauss 0.3 K=4, fixed draw kept | 3.94e-03 (307/77824) | 3.14e-04 (302/962560) |
| Gauss 0.3 K=4, re-drawn every round | 3.80e-03 (311/81920) | 3.07e-04 (302/983040) |
| Gauss 0.3 K=16, 2 rounds, cleared | 2.25e-03 (304/135168) | 1.60e-04 (301/1884160) |
| Gauss 0.3 K=16, fixed draw kept | 3.01e-03 (308/102400) | 2.09e-04 (300/1433600) |
| Gauss 0.3 K=16, re-drawn every round | 3.39e-03 (319/94208) | 2.49e-04 (300/1204224) |
| Gauss 0.6 K=4, 2 rounds, cleared | 3.13e-03 (308/98304) | 2.46e-04 (300/1220608) |
| Gauss 0.6 K=4, fixed draw kept | 4.45e-03 (310/69632) | 3.83e-04 (301/786432) |
| Gauss 0.6 K=4, re-drawn every round | 4.45e-03 (310/69632) | 3.83e-04 (301/786432) |
| Gauss 0.6 K=16, 2 rounds, cleared | 2.32e-03 (304/131072) | 1.69e-04 (301/1781760) |
| Gauss 0.6 K=16, fixed draw kept | 4.42e-03 (308/69632) | 3.76e-04 (302/802816) |
| Gauss 0.6 K=16, re-drawn every round | 4.44e-03 (309/69632) | 3.76e-04 (302/802816) |

B = 1 mean / p99 ms:

| decoder | 2.5 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 0.065 / 0.196 | 0.053 / 0.088 |
| Learned (GNN) K=4, 2 rounds, cleared | 0.109 / 1.312 | 0.087 / 0.148 |
| Gauss 0.3 K=4, 2 rounds, cleared | 0.111 / 0.733 | 0.088 / 0.163 |
| Gauss 0.3 K=4, fixed draw kept | 0.106 / 0.548 | 0.087 / 0.137 |
| Gauss 0.3 K=4, re-drawn every round | 0.155 / 0.891 | 0.093 / 0.143 |
| Gauss 0.3 K=16, 2 rounds, cleared | 0.105 / 0.719 | 0.087 / 0.135 |
| Gauss 0.3 K=16, fixed draw kept | 0.102 / 0.553 | 0.091 / 0.169 |
| Gauss 0.3 K=16, re-drawn every round | 0.137 / 0.921 | 0.096 / 0.162 |
| Gauss 0.6 K=4, 2 rounds, cleared | 0.132 / 0.774 | 0.089 / 0.135 |
| Gauss 0.6 K=4, fixed draw kept | 0.107 / 0.579 | 0.088 / 0.134 |
| Gauss 0.6 K=4, re-drawn every round | 0.138 / 0.892 | 0.095 / 0.135 |
| Gauss 0.6 K=16, 2 rounds, cleared | 0.109 / 0.762 | 0.092 / 0.145 |
| Gauss 0.6 K=16, fixed draw kept | 0.108 / 0.589 | 0.090 / 0.140 |
| Gauss 0.6 K=16, re-drawn every round | 0.142 / 0.913 | 0.105 / 0.196 |
