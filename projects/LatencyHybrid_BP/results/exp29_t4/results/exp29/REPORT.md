# Experiment 18: FER curves and B = 1 latency vs Eb/N0 (T4, one session per code)



FER: frames until >= 300 frame errors or 4194304 frames (1048576 for the SGT rows); latency: B = 1 mean / p99 over 1000 frames at every point.



## 5G_BG1_k528_n704

FER (frame errors / frames):

| decoder | 3.25 dB | 3.5 dB |
|---|---|---|
| Layered BP(200) | 1.35e-03 (305/225280) | 2.14e-04 (300/1400832) |
| Gauss 0.3 K=16 | 5.23e-04 (302/577536) | 5.56e-05 (233/4194304) |
| SGT copy + 14 Gauss, K=16 | 5.18e-04 (301/581632) | 5.72e-05 (240/4194304) |
| Gauss 0.3 K=2 | 1.25e-03 (302/241664) | 1.68e-04 (300/1781760) |
| SGT K=2 (copy 0 + SGT) | 1.35e-03 (305/225280) | 2.18e-04 (300/1376256) |
| Sparse Gauss 1 on 10% least confident, K=16 | 5.61e-04 (301/536576) | 5.89e-05 (247/4194304) |
| Sparse Gauss 3 on 10% least confident, K=16 | 5.27e-04 (300/569344) | 5.70e-05 (239/4194304) |

B = 1 mean / p99 ms:

| decoder | 3.25 dB | 3.5 dB |
|---|---|---|
| Layered BP(200) | 0.095 / 0.160 | 0.085 / 0.159 |
| Gauss 0.3 K=16 | 0.130 / 0.191 | 0.121 / 0.209 |
| SGT copy + 14 Gauss, K=16 | 0.130 / 0.198 | 0.126 / 0.218 |
| Gauss 0.3 K=2 | 0.129 / 0.214 | 0.120 / 0.192 |
| SGT K=2 (copy 0 + SGT) | 0.128 / 0.204 | 0.126 / 0.200 |
| Sparse Gauss 1 on 10% least confident, K=16 | 0.131 / 0.210 | 0.121 / 0.201 |
| Sparse Gauss 3 on 10% least confident, K=16 | 0.130 / 0.202 | 0.122 / 0.196 |

## 5G_BG1_k1056_n1408

FER (frame errors / frames):

| decoder | 2.75 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 4.20e-03 (310/73728) | 2.35e-04 (300/1277952) |
| Gauss 0.3 K=16 | 3.04e-03 (311/102400) | 1.31e-04 (300/2293760) |
| SGT copy + 14 Gauss, K=16 | 2.99e-03 (306/102400) | 1.29e-04 (300/2322432) |
| Gauss 0.3 K=2 | 4.52e-03 (315/69632) | 2.50e-04 (300/1200128) |
| SGT K=2 (copy 0 + SGT) | 4.37e-03 (304/69632) | 2.44e-04 (301/1232896) |
| Sparse Gauss 1 on 10% least confident, K=16 | 3.06e-03 (313/102400) | 1.31e-04 (300/2297856) |
| Sparse Gauss 3 on 10% least confident, K=16 | 3.06e-03 (301/98304) | 1.33e-04 (301/2256896) |

B = 1 mean / p99 ms:

| decoder | 2.75 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 0.309 / 0.936 | 0.226 / 0.415 |
| Gauss 0.3 K=16 | 0.335 / 1.817 | 0.257 / 0.450 |
| SGT copy + 14 Gauss, K=16 | 0.444 / 7.390 | 0.272 / 0.456 |
| Gauss 0.3 K=2 | 0.340 / 1.579 | 0.262 / 0.454 |
| SGT K=2 (copy 0 + SGT) | 0.443 / 7.238 | 0.270 / 0.462 |
| Sparse Gauss 1 on 10% least confident, K=16 | 0.338 / 1.996 | 0.259 / 0.455 |
| Sparse Gauss 3 on 10% least confident, K=16 | 0.339 / 1.940 | 0.264 / 0.464 |

## 5G_BG2_k128_n256

FER (frame errors / frames):

| decoder | 2.5 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 3.51e-03 (302/86016) | 2.90e-04 (304/1048576) |
| Gauss 0.3 K=16 | 2.25e-03 (304/135168) | 1.59e-04 (300/1884160) |
| SGT copy + 14 Gauss, K=16 | 2.23e-03 (301/135168) | 1.57e-04 (300/1916928) |
| Gauss 0.3 K=2 | 3.62e-03 (311/86016) | 3.10e-04 (301/970752) |
| SGT K=2 (copy 0 + SGT) | 3.47e-03 (313/90112) | 2.92e-04 (300/1028096) |
| Sparse Gauss 1 on 10% least confident, K=16 | 2.29e-03 (300/131072) | 1.65e-04 (300/1818624) |
| Sparse Gauss 3 on 10% least confident, K=16 | 2.33e-03 (306/131072) | 1.69e-04 (301/1781760) |

B = 1 mean / p99 ms:

| decoder | 2.5 dB | 3.0 dB |
|---|---|---|
| Layered BP(200) | 0.073 / 0.227 | 0.053 / 0.097 |
| Gauss 0.3 K=16 | 0.107 / 0.745 | 0.088 / 0.139 |
| SGT copy + 14 Gauss, K=16 | 0.118 / 1.850 | 0.088 / 0.141 |
| Gauss 0.3 K=2 | 0.104 / 0.723 | 0.086 / 0.121 |
| SGT K=2 (copy 0 + SGT) | 0.116 / 1.797 | 0.086 / 0.122 |
| Sparse Gauss 1 on 10% least confident, K=16 | 0.103 / 0.806 | 0.097 / 0.161 |
| Sparse Gauss 3 on 10% least confident, K=16 | 0.104 / 0.841 | 0.086 / 0.122 |
