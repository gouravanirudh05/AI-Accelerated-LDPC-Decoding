# Experiment 18: FER curves and B = 1 latency vs Eb/N0 (T4, one session per code)



FER: frames until >= 100 frame errors or 4194304 frames (1048576 for the SGT rows); latency: B = 1 mean / p99 over 1000 frames at every point.



## 5G_BG1_k528_n704

FER (frame errors / frames):

| decoder | 3.0 dB | 3.25 dB | 3.5 dB | 3.75 dB | 4.0 dB |
|---|---|---|---|---|---|
| Layered BP(200) | 7.87e-03 (129/16384) | 1.38e-03 (102/73728) | 2.20e-04 (100/454656) | 4.50e-05 (102/2269184) | 1.17e-05 (49/4194304) |
| LatencyHybrid cap 100, 4 learned rounds, B=1 graphed tail | 6.53e-03 (107/16384) | 1.15e-03 (104/90112) | 1.91e-04 (100/524288) | 4.04e-05 (100/2473984) | 9.30e-06 (39/4194304) |
| LatencyHybrid cap 100, 3 learned rounds, B=1 graphed tail | 6.71e-03 (110/16384) | 1.19e-03 (102/86016) | 1.94e-04 (100/516096) | 3.72e-05 (100/2686976) | 1.03e-05 (43/4194304) |
| LatencyHybrid cap 100, 2 learned rounds, B=1 graphed tail | 6.65e-03 (109/16384) | 1.28e-03 (105/81920) | 1.91e-04 (100/524288) | 3.96e-05 (100/2527232) | 1.05e-05 (44/4194304) |
| LatencyHybrid cap 100, 1 learned round, B=1 graphed tail | 6.84e-03 (112/16384) | 1.36e-03 (100/73728) | 2.02e-04 (100/495616) | 4.07e-05 (102/2506752) | 1.05e-05 (44/4194304) |

B = 1 mean / p99 ms:

| decoder | 3.0 dB | 3.25 dB | 3.5 dB | 3.75 dB | 4.0 dB |
|---|---|---|---|---|---|
| Layered BP(200) | 0.201 / 1.954 | 0.095 / 0.188 | 0.085 / 0.154 | 0.080 / 0.116 | 0.074 / 0.104 |
| LatencyHybrid cap 100, 4 learned rounds, B=1 graphed tail | 0.198 / 2.796 | 0.126 / 0.179 | 0.123 / 0.213 | 0.112 / 0.151 | 0.106 / 0.157 |
| LatencyHybrid cap 100, 3 learned rounds, B=1 graphed tail | 0.195 / 2.441 | 0.128 / 0.203 | 0.121 / 0.211 | 0.115 / 0.168 | 0.107 / 0.189 |
| LatencyHybrid cap 100, 2 learned rounds, B=1 graphed tail | 0.190 / 1.948 | 0.125 / 0.183 | 0.118 / 0.194 | 0.113 / 0.151 | 0.107 / 0.180 |
| LatencyHybrid cap 100, 1 learned round, B=1 graphed tail | 0.172 / 1.320 | 0.130 / 0.230 | 0.124 / 0.218 | 0.114 / 0.168 | 0.106 / 0.151 |

## 5G_BG1_k1056_n1408

FER (frame errors / frames):

| decoder | 2.5 dB | 2.75 dB | 3.0 dB | 3.25 dB | 3.5 dB |
|---|---|---|---|---|---|
| Layered BP(200) | 4.83e-02 (198/4096) | 4.35e-03 (107/24576) | 2.18e-04 (101/462848) | 1.17e-05 (49/4194304) | 1.43e-06 (6/4194304) |
| LatencyHybrid cap 100, 4 learned rounds, B=1 graphed tail | 4.03e-02 (165/4096) | 4.07e-03 (100/24576) | 1.73e-04 (100/577536) | 9.30e-06 (39/4194304) | 1.43e-06 (6/4194304) |
| LatencyHybrid cap 100, 3 learned rounds, B=1 graphed tail | 4.22e-02 (173/4096) | 4.11e-03 (101/24576) | 1.73e-04 (100/577536) | 8.11e-06 (34/4194304) | 1.43e-06 (6/4194304) |
| LatencyHybrid cap 100, 2 learned rounds, B=1 graphed tail | 4.27e-02 (175/4096) | 4.23e-03 (104/24576) | 1.76e-04 (100/569344) | 9.30e-06 (39/4194304) | 1.43e-06 (6/4194304) |
| LatencyHybrid cap 100, 1 learned round, B=1 graphed tail | 4.61e-02 (189/4096) | 4.31e-03 (106/24576) | 2.07e-04 (100/483328) | 9.30e-06 (39/4194304) | 1.43e-06 (6/4194304) |

B = 1 mean / p99 ms:

| decoder | 2.5 dB | 2.75 dB | 3.0 dB | 3.25 dB | 3.5 dB |
|---|---|---|---|---|---|
| Layered BP(200) | 0.629 / 7.038 | 0.311 / 0.942 | 0.231 / 0.420 | 0.193 / 0.297 | 0.172 / 0.245 |
| LatencyHybrid cap 100, 4 learned rounds, B=1 graphed tail | 0.710 / 6.478 | 0.360 / 3.709 | 0.262 / 0.451 | 0.224 / 0.335 | 0.207 / 0.284 |
| LatencyHybrid cap 100, 3 learned rounds, B=1 graphed tail | 0.669 / 5.852 | 0.355 / 3.024 | 0.263 / 0.448 | 0.224 / 0.333 | 0.203 / 0.280 |
| LatencyHybrid cap 100, 2 learned rounds, B=1 graphed tail | 0.627 / 5.208 | 0.347 / 2.402 | 0.259 / 0.447 | 0.223 / 0.345 | 0.204 / 0.282 |
| LatencyHybrid cap 100, 1 learned round, B=1 graphed tail | 0.583 / 4.577 | 0.335 / 1.829 | 0.258 / 0.446 | 0.222 / 0.325 | 0.203 / 0.289 |

## 5G_BG2_k128_n256

FER (frame errors / frames):

| decoder | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB |
|---|---|---|---|---|---|
| Layered BP(200) | 3.36e-03 (110/32768) | 3.15e-04 (102/323584) | 2.05e-05 (86/4194304) | 1.91e-06 (8/4194304) | 4.77e-07 (2/4194304) |
| LatencyHybrid cap 100, 4 learned rounds, B=1 graphed tail | 2.71e-03 (100/36864) | 2.16e-04 (100/462848) | 1.62e-05 (68/4194304) | 1.67e-06 (7/4194304) | 4.77e-07 (2/4194304) |
| LatencyHybrid cap 100, 3 learned rounds, B=1 graphed tail | 3.11e-03 (102/32768) | 2.28e-04 (101/442368) | 1.67e-05 (70/4194304) | 1.43e-06 (6/4194304) | 4.77e-07 (2/4194304) |
| LatencyHybrid cap 100, 2 learned rounds, B=1 graphed tail | 2.79e-03 (103/36864) | 2.49e-04 (100/401408) | 1.72e-05 (72/4194304) | 1.19e-06 (5/4194304) | 4.77e-07 (2/4194304) |
| LatencyHybrid cap 100, 1 learned round, B=1 graphed tail | 2.96e-03 (109/36864) | 2.71e-04 (101/372736) | 1.84e-05 (77/4194304) | 1.43e-06 (6/4194304) | 4.77e-07 (2/4194304) |

B = 1 mean / p99 ms:

| decoder | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB |
|---|---|---|---|---|---|
| Layered BP(200) | 0.085 / 0.299 | 0.051 / 0.087 | 0.047 / 0.067 | 0.045 / 0.072 | 0.043 / 0.066 |
| LatencyHybrid cap 100, 4 learned rounds, B=1 graphed tail | 0.111 / 1.601 | 0.081 / 0.122 | 0.077 / 0.107 | 0.074 / 0.097 | 0.071 / 0.095 |
| LatencyHybrid cap 100, 3 learned rounds, B=1 graphed tail | 0.113 / 1.631 | 0.084 / 0.154 | 0.078 / 0.129 | 0.075 / 0.100 | 0.072 / 0.100 |
| LatencyHybrid cap 100, 2 learned rounds, B=1 graphed tail | 0.103 / 1.167 | 0.082 / 0.117 | 0.076 / 0.103 | 0.077 / 0.129 | 0.073 / 0.106 |
| LatencyHybrid cap 100, 1 learned round, B=1 graphed tail | 0.102 / 0.735 | 0.081 / 0.120 | 0.078 / 0.108 | 0.075 / 0.147 | 0.071 / 0.094 |
