# Experiment 18: FER curves and B = 1 latency vs Eb/N0 (T4, one session per code)



FER: frames until >= 300 frame errors or 4194304 frames (1048576 for the SGT rows); latency: B = 1 mean / p99 over 1000 frames at every point.



## 5G_BG1_k528_n704

FER (frame errors / frames):

| decoder | 3.25 dB | 3.5 dB |
|---|---|---|
| Layered BP(200) | 1.35e-03 (305/225280) | 2.14e-04 (300/1400832) |
| K=1 (plain, same cap) | 1.74e-03 (300/172032) | 3.01e-04 (303/1007616) |
| Gauss 0.3 K=2 [equal compute] | 1.25e-03 (302/241664) | 1.68e-04 (300/1781760) |
| SGT checkpoint K=2 (copy 0 + SGT, not fine-tuned) | 1.40e-03 (305/217088) | 2.27e-04 (300/1318912) |
| SGT fine-tuned K=2 (copy 0 + SGT) [gate] | 1.35e-03 (305/225280) | 2.11e-04 (301/1429504) |
| Gauss 0.3 K=16 [equal latency] | 5.23e-04 (302/577536) | 5.56e-05 (233/4194304) |
| Gauss 0.3 K=64 [equal latency] | 4.00e-04 (300/749568) | 3.74e-05 (157/4194304) |

B = 1 mean / p99 ms:

| decoder | 3.25 dB | 3.5 dB |
|---|---|---|
| Layered BP(200) | 0.096 / 0.154 | 0.087 / 0.150 |
| K=1 (plain, same cap) | 0.130 / 0.213 | 0.123 / 0.209 |
| Gauss 0.3 K=2 [equal compute] | 0.130 / 0.202 | 0.122 / 0.228 |
| SGT checkpoint K=2 (copy 0 + SGT, not fine-tuned) | 0.129 / 0.201 | 0.123 / 0.208 |
| SGT fine-tuned K=2 (copy 0 + SGT) [gate] | 0.133 / 0.199 | 0.122 / 0.205 |
| Gauss 0.3 K=16 [equal latency] | 0.131 / 0.201 | 0.124 / 0.227 |
| Gauss 0.3 K=64 [equal latency] | 0.148 / 0.270 | 0.124 / 0.205 |

## 5G_BG1_k1056_n1408

FER (frame errors / frames):

| decoder | 2.75 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 4.20e-03 (310/73728) | 2.35e-04 (300/1277952) |
| K=1 (plain, same cap) | 5.24e-03 (322/61440) | 3.18e-04 (300/942080) |
| Gauss 0.3 K=2 [equal compute] | 4.52e-03 (315/69632) | 2.50e-04 (300/1200128) |
| SGT checkpoint K=2 (copy 0 + SGT, not fine-tuned) | 4.48e-03 (312/69632) | 2.55e-04 (301/1179648) |
| SGT fine-tuned K=2 (copy 0 + SGT) [gate] | 4.58e-03 (300/65536) | 2.58e-04 (300/1163264) |
| Gauss 0.3 K=16 [equal latency] | 3.04e-03 (311/102400) | 1.31e-04 (300/2293760) |
| Gauss 0.3 K=64 [equal latency] | 2.51e-03 (308/122880) | 9.17e-05 (300/3272704) |

B = 1 mean / p99 ms:

| decoder | 2.75 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 0.310 / 0.940 | 0.229 / 0.420 |
| K=1 (plain, same cap) | 0.333 / 1.517 | 0.256 / 0.453 |
| Gauss 0.3 K=2 [equal compute] | 0.335 / 1.613 | 0.259 / 0.452 |
| SGT checkpoint K=2 (copy 0 + SGT, not fine-tuned) | 0.358 / 2.689 | 0.264 / 0.456 |
| SGT fine-tuned K=2 (copy 0 + SGT) [gate] | 0.354 / 2.725 | 0.262 / 0.449 |
| Gauss 0.3 K=16 [equal latency] | 0.333 / 1.805 | 0.260 / 0.453 |
| Gauss 0.3 K=64 [equal latency] | 0.384 / 2.941 | 0.269 / 0.454 |

## 5G_BG2_k128_n256

FER (frame errors / frames):

| decoder | 2.5 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 3.51e-03 (302/86016) | 2.90e-04 (304/1048576) |
| K=1 (plain, same cap) | 4.45e-03 (310/69632) | 3.83e-04 (301/786432) |
| Gauss 0.3 K=2 [equal compute] | 3.62e-03 (311/86016) | 3.10e-04 (301/970752) |
| SGT checkpoint K=2 (copy 0 + SGT, not fine-tuned) | 3.53e-03 (304/86016) | 2.87e-04 (301/1048576) |
| SGT fine-tuned K=2 (copy 0 + SGT) [gate] | 3.64e-03 (313/86016) | 3.10e-04 (301/970752) |
| Gauss 0.3 K=16 [equal latency] | 2.25e-03 (304/135168) | 1.59e-04 (300/1884160) |
| Gauss 0.3 K=64 [equal latency] | 1.60e-03 (302/188416) | 1.16e-04 (300/2580480) |

B = 1 mean / p99 ms:

| decoder | 2.5 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 0.065 / 0.196 | 0.051 / 0.078 |
| K=1 (plain, same cap) | 0.140 / 1.152 | 0.087 / 0.138 |
| Gauss 0.3 K=2 [equal compute] | 0.116 / 0.868 | 0.093 / 0.134 |
| SGT checkpoint K=2 (copy 0 + SGT, not fine-tuned) | 0.116 / 1.378 | 0.093 / 0.144 |
| SGT fine-tuned K=2 (copy 0 + SGT) [gate] | 0.113 / 1.358 | 0.095 / 0.142 |
| Gauss 0.3 K=16 [equal latency] | 0.105 / 0.739 | 0.097 / 0.163 |
| Gauss 0.3 K=64 [equal latency] | 0.115 / 0.814 | 0.089 / 0.135 |
