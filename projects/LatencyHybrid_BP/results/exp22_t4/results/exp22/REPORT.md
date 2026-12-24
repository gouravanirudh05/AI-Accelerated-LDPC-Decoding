# Experiment 18: FER curves and B = 1 latency vs Eb/N0 (T4, one session per code)



FER: frames until >= 100 frame errors or 4194304 frames (1048576 for the SGT rows); latency: B = 1 mean / p99 over 1000 frames at every point.



## 5G_BG1_k528_n704

FER (frame errors / frames):

| decoder | 3.0 dB | 3.25 dB | 3.5 dB | 3.75 dB | 4.0 dB |
|---|---|---|---|---|---|
| Layered BP(200) | 7.87e-03 (129/16384) | 1.38e-03 (102/73728) | 2.20e-04 (100/454656) | 4.50e-05 (102/2269184) | 1.17e-05 (49/4194304) |
| LatencyHybrid front 12, cap 100, warm tail + round kernel | 6.29e-03 (103/16384) | 1.17e-03 (105/90112) | 1.95e-04 (100/512000) | 4.03e-05 (101/2506752) | 1.03e-05 (43/4194304) |
| LatencyHybrid front 12, cap 200, warm tail + round kernel | 5.91e-03 (121/20480) | 9.77e-04 (104/106496) | 1.45e-04 (101/696320) | 2.92e-05 (100/3424256) | 8.11e-06 (34/4194304) |
| LatencyHybrid cap 100, B=1 graphed tail | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) |
| LatencyHybrid cap 200, B=1 graphed tail | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) |
| LatencyHybrid cap 100, B=1 graphed tail, compiled module | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) |

B = 1 mean / p99 ms:

| decoder | 3.0 dB | 3.25 dB | 3.5 dB | 3.75 dB | 4.0 dB |
|---|---|---|---|---|---|
| Layered BP(200) | 0.158 / 2.023 | 0.094 / 0.163 | 0.085 / 0.146 | 0.082 / 0.128 | 0.075 / 0.108 |
| LatencyHybrid front 12, cap 100, warm tail + round kernel | 0.251 / 5.004 | 0.130 / 0.193 | 0.123 / 0.184 | 0.117 / 0.163 | 0.106 / 0.140 |
| LatencyHybrid front 12, cap 200, warm tail + round kernel | 0.264 / 4.941 | 0.130 / 0.208 | 0.123 / 0.198 | 0.116 / 0.155 | 0.108 / 0.179 |
| LatencyHybrid cap 100, B=1 graphed tail | 0.197 / 2.795 | 0.125 / 0.194 | 0.119 / 0.198 | 0.112 / 0.172 | 0.104 / 0.147 |
| LatencyHybrid cap 200, B=1 graphed tail | 0.221 / 3.030 | 0.126 / 0.191 | 0.118 / 0.177 | 0.113 / 0.173 | 0.106 / 0.180 |
| LatencyHybrid cap 100, B=1 graphed tail, compiled module | 0.271 / 3.717 | 0.129 / 0.202 | 0.117 / 0.194 | 0.124 / 0.189 | 0.123 / 0.218 |

## 5G_BG1_k1056_n1408

FER (frame errors / frames):

| decoder | 2.5 dB | 2.75 dB | 3.0 dB | 3.25 dB | 3.5 dB |
|---|---|---|---|---|---|
| Layered BP(200) | 4.83e-02 (198/4096) | 4.35e-03 (107/24576) | 2.18e-04 (101/462848) | 1.17e-05 (49/4194304) | 1.43e-06 (6/4194304) |
| LatencyHybrid front 12, cap 100, warm tail + round kernel | 4.10e-02 (168/4096) | 3.84e-03 (110/28672) | 1.78e-04 (100/561152) | 8.58e-06 (36/4194304) | 1.43e-06 (6/4194304) |
| LatencyHybrid front 12, cap 200, warm tail + round kernel | 3.93e-02 (161/4096) | 3.52e-03 (101/28672) | 1.45e-04 (100/688128) | 6.68e-06 (28/4194304) | 1.43e-06 (6/4194304) |
| LatencyHybrid cap 100, B=1 graphed tail | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) |
| LatencyHybrid cap 200, B=1 graphed tail | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) |
| LatencyHybrid cap 100, B=1 graphed tail, compiled module | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) |

B = 1 mean / p99 ms:

| decoder | 2.5 dB | 2.75 dB | 3.0 dB | 3.25 dB | 3.5 dB |
|---|---|---|---|---|---|
| Layered BP(200) | 0.625 / 7.039 | 0.313 / 0.945 | 0.226 / 0.420 | 0.192 / 0.283 | 0.171 / 0.244 |
| LatencyHybrid front 12, cap 100, warm tail + round kernel | 0.911 / 8.365 | 0.407 / 5.638 | 0.271 / 0.455 | 0.226 / 0.336 | 0.203 / 0.279 |
| LatencyHybrid front 12, cap 200, warm tail + round kernel | 1.041 / 11.985 | 0.435 / 5.756 | 0.275 / 0.450 | 0.227 / 0.338 | 0.204 / 0.280 |
| LatencyHybrid cap 100, B=1 graphed tail | 0.710 / 6.472 | 0.364 / 3.749 | 0.275 / 0.451 | 0.222 / 0.321 | 0.202 / 0.279 |
| LatencyHybrid cap 200, B=1 graphed tail | 0.834 / 10.244 | 0.377 / 3.757 | 0.265 / 0.455 | 0.224 / 0.320 | 0.203 / 0.281 |
| LatencyHybrid cap 100, B=1 graphed tail, compiled module | 0.679 / 6.179 | 0.353 / 3.247 | 0.260 / 0.447 | 0.224 / 0.341 | 0.203 / 0.278 |

## 5G_BG2_k128_n256

FER (frame errors / frames):

| decoder | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB |
|---|---|---|---|---|---|
| Layered BP(200) | 3.36e-03 (110/32768) | 3.15e-04 (102/323584) | 2.05e-05 (86/4194304) | 1.91e-06 (8/4194304) | 4.77e-07 (2/4194304) |
| LatencyHybrid front 12, cap 100, warm tail + round kernel | 2.64e-03 (108/40960) | 2.28e-04 (100/438272) | 1.60e-05 (67/4194304) | 1.19e-06 (5/4194304) | 4.77e-07 (2/4194304) |
| LatencyHybrid front 12, cap 200, warm tail + round kernel | 2.22e-03 (100/45056) | 1.75e-04 (102/581632) | 1.45e-05 (61/4194304) | 1.19e-06 (5/4194304) | 4.77e-07 (2/4194304) |
| LatencyHybrid cap 100, B=1 graphed tail | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) |
| LatencyHybrid cap 200, B=1 graphed tail | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) |
| LatencyHybrid cap 100, B=1 graphed tail, compiled module | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) | nan (0/0) |

B = 1 mean / p99 ms:

| decoder | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB |
|---|---|---|---|---|---|
| Layered BP(200) | 0.081 / 0.257 | 0.052 / 0.086 | 0.047 / 0.064 | 0.045 / 0.063 | 0.042 / 0.056 |
| LatencyHybrid front 12, cap 100, warm tail + round kernel | 0.169 / 3.278 | 0.084 / 0.123 | 0.083 / 0.137 | 0.077 / 0.141 | 0.075 / 0.108 |
| LatencyHybrid front 12, cap 200, warm tail + round kernel | 0.174 / 3.341 | 0.085 / 0.128 | 0.078 / 0.105 | 0.078 / 0.148 | 0.076 / 0.164 |
| LatencyHybrid cap 100, B=1 graphed tail | 0.116 / 1.606 | 0.099 / 0.188 | 0.098 / 0.162 | 0.096 / 0.134 | 0.092 / 0.122 |
| LatencyHybrid cap 200, B=1 graphed tail | 0.181 / 2.963 | 0.094 / 0.141 | 0.088 / 0.125 | 0.085 / 0.117 | 0.092 / 0.124 |
| LatencyHybrid cap 100, B=1 graphed tail, compiled module | 0.184 / 2.364 | 0.113 / 0.172 | 0.102 / 0.142 | 0.096 / 0.130 | 0.104 / 0.177 |
