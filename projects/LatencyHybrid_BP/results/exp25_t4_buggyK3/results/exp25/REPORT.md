# Experiment 18: FER curves and B = 1 latency vs Eb/N0 (T4, one session per code)



FER: frames until >= 300 frame errors or 4194304 frames (1048576 for the SGT rows); latency: B = 1 mean / p99 over 1000 frames at every point.



## 5G_BG1_k528_n704

FER (frame errors / frames):

| decoder | 3.25 dB | 3.5 dB |
|---|---|---|
| Layered BP(200) | 1.35e-03 (305/225280) | 2.14e-04 (300/1400832) |
| Learned (GNN) K=4, 2 rounds, cleared | 1.27e-03 (307/241664) | 1.99e-04 (300/1507328) |
| Gauss .3 K=4, 2 rounds, cleared (exp24) | 9.36e-04 (303/323584) | 1.31e-04 (300/2297856) |
| Gauss 0.3 K=4, fixed draw kept | 1.73e-03 (304/176128) | 2.82e-04 (301/1069056) |
| Gauss 0.3 K=4, re-drawn every round | 1.73e-03 (305/176128) | 2.85e-04 (300/1052672) |
| Gauss 0.3 K=16, fixed draw kept | 1.73e-03 (304/176128) | 2.82e-04 (301/1069056) |
| Gauss 0.3 K=16, re-drawn every round | 1.73e-03 (305/176128) | 2.85e-04 (300/1052672) |
| Gauss 0.6 K=4, fixed draw kept | 1.74e-03 (300/172032) | 3.01e-04 (303/1007616) |
| Gauss 0.6 K=4, re-drawn every round | 1.74e-03 (300/172032) | 3.01e-04 (303/1007616) |
| Gauss 0.6 K=16, fixed draw kept | 1.74e-03 (300/172032) | 3.01e-04 (303/1007616) |
| Gauss 0.6 K=16, re-drawn every round | 1.74e-03 (300/172032) | 3.01e-04 (303/1007616) |

B = 1 mean / p99 ms:

| decoder | 3.25 dB | 3.5 dB |
|---|---|---|
| Layered BP(200) | 0.096 / 0.168 | 0.086 / 0.157 |
| Learned (GNN) K=4, 2 rounds, cleared | 0.134 / 0.236 | 0.126 / 0.228 |
| Gauss .3 K=4, 2 rounds, cleared (exp24) | 0.130 / 0.222 | 0.125 / 0.200 |
| Gauss 0.3 K=4, fixed draw kept | 0.133 / 0.196 | 0.126 / 0.210 |
| Gauss 0.3 K=4, re-drawn every round | 0.136 / 0.237 | 0.128 / 0.219 |
| Gauss 0.3 K=16, fixed draw kept | 0.134 / 0.218 | 0.127 / 0.226 |
| Gauss 0.3 K=16, re-drawn every round | 0.138 / 0.236 | 0.132 / 0.227 |
| Gauss 0.6 K=4, fixed draw kept | 0.133 / 0.212 | 0.125 / 0.208 |
| Gauss 0.6 K=4, re-drawn every round | 0.140 / 0.213 | 0.133 / 0.233 |
| Gauss 0.6 K=16, fixed draw kept | 0.134 / 0.215 | 0.127 / 0.207 |
| Gauss 0.6 K=16, re-drawn every round | 0.140 / 0.236 | 0.140 / 0.233 |

## 5G_BG1_k1056_n1408

FER (frame errors / frames):

| decoder | 2.75 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 4.20e-03 (310/73728) | 2.35e-04 (300/1277952) |
| Learned (GNN) K=4, 2 rounds, cleared | 3.92e-03 (305/77824) | 2.04e-04 (300/1470464) |
| Gauss .3 K=4, 2 rounds, cleared (exp24) | 4.00e-03 (311/77824) | 2.09e-04 (300/1433600) |
| Gauss 0.3 K=4, fixed draw kept | 5.24e-03 (322/61440) | 3.09e-04 (300/970752) |
| Gauss 0.3 K=4, re-drawn every round | 5.24e-03 (322/61440) | 3.12e-04 (300/962560) |
| Gauss 0.3 K=16, fixed draw kept | 5.24e-03 (322/61440) | 3.09e-04 (300/970752) |
| Gauss 0.3 K=16, re-drawn every round | 5.24e-03 (322/61440) | 3.12e-04 (300/962560) |
| Gauss 0.6 K=4, fixed draw kept | 5.24e-03 (322/61440) | 3.18e-04 (300/942080) |
| Gauss 0.6 K=4, re-drawn every round | 5.24e-03 (322/61440) | 3.18e-04 (300/942080) |
| Gauss 0.6 K=16, fixed draw kept | 5.24e-03 (322/61440) | 3.18e-04 (300/942080) |
| Gauss 0.6 K=16, re-drawn every round | 5.24e-03 (322/61440) | 3.18e-04 (300/942080) |

B = 1 mean / p99 ms:

| decoder | 2.75 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 0.310 / 0.950 | 0.228 / 0.420 |
| Learned (GNN) K=4, 2 rounds, cleared | 0.351 / 2.504 | 0.261 / 0.457 |
| Gauss .3 K=4, 2 rounds, cleared (exp24) | 0.335 / 1.636 | 0.260 / 0.454 |
| Gauss 0.3 K=4, fixed draw kept | 0.331 / 1.411 | 0.256 / 0.450 |
| Gauss 0.3 K=4, re-drawn every round | 0.409 / 2.455 | 0.281 / 0.475 |
| Gauss 0.3 K=16, fixed draw kept | 0.352 / 1.547 | 0.266 / 0.466 |
| Gauss 0.3 K=16, re-drawn every round | 0.407 / 2.275 | 0.275 / 0.460 |
| Gauss 0.6 K=4, fixed draw kept | 0.335 / 1.460 | 0.262 / 0.474 |
| Gauss 0.6 K=4, re-drawn every round | 0.392 / 2.124 | 0.274 / 0.470 |
| Gauss 0.6 K=16, fixed draw kept | 0.338 / 1.548 | 0.260 / 0.453 |
| Gauss 0.6 K=16, re-drawn every round | 0.403 / 2.255 | 0.279 / 0.471 |

## 5G_BG2_k128_n256

FER (frame errors / frames):

| decoder | 2.5 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 3.51e-03 (302/86016) | 2.90e-04 (304/1048576) |
| Learned (GNN) K=4, 2 rounds, cleared | 3.09e-03 (304/98304) | 2.59e-04 (300/1159168) |
| Gauss .3 K=4, 2 rounds, cleared (exp24) | 3.33e-03 (314/94208) | 2.75e-04 (301/1093632) |
| Gauss 0.3 K=4, fixed draw kept | 4.12e-03 (304/73728) | 3.31e-04 (300/905216) |
| Gauss 0.3 K=4, re-drawn every round | 4.07e-03 (300/73728) | 3.23e-04 (303/937984) |
| Gauss 0.3 K=16, fixed draw kept | 4.12e-03 (304/73728) | 3.31e-04 (300/905216) |
| Gauss 0.3 K=16, re-drawn every round | 4.07e-03 (300/73728) | 3.23e-04 (303/937984) |
| Gauss 0.6 K=4, fixed draw kept | 4.47e-03 (311/69632) | 3.83e-04 (301/786432) |
| Gauss 0.6 K=4, re-drawn every round | 4.45e-03 (310/69632) | 3.83e-04 (301/786432) |
| Gauss 0.6 K=16, fixed draw kept | 4.47e-03 (311/69632) | 3.83e-04 (301/786432) |
| Gauss 0.6 K=16, re-drawn every round | 4.45e-03 (310/69632) | 3.83e-04 (301/786432) |

B = 1 mean / p99 ms:

| decoder | 2.5 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 0.064 / 0.194 | 0.051 / 0.089 |
| Learned (GNN) K=4, 2 rounds, cleared | 0.106 / 1.258 | 0.087 / 0.131 |
| Gauss .3 K=4, 2 rounds, cleared (exp24) | 0.103 / 0.702 | 0.086 / 0.132 |
| Gauss 0.3 K=4, fixed draw kept | 0.100 / 0.552 | 0.084 / 0.126 |
| Gauss 0.3 K=4, re-drawn every round | 0.133 / 0.907 | 0.095 / 0.167 |
| Gauss 0.3 K=16, fixed draw kept | 0.101 / 0.593 | 0.088 / 0.141 |
| Gauss 0.3 K=16, re-drawn every round | 0.140 / 0.960 | 0.094 / 0.157 |
| Gauss 0.6 K=4, fixed draw kept | 0.107 / 0.562 | 0.090 / 0.143 |
| Gauss 0.6 K=4, re-drawn every round | 0.138 / 0.868 | 0.099 / 0.165 |
| Gauss 0.6 K=16, fixed draw kept | 0.104 / 0.599 | 0.093 / 0.131 |
| Gauss 0.6 K=16, re-drawn every round | 0.138 / 0.925 | 0.098 / 0.155 |
