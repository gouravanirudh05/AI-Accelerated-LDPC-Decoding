# final_sgt_sgt_eec_5g_5G_BG2_k128_n256

## final_sgt_sgt_eec_5g_5G_BG2_k128_n256_5G_BG2_k128_n256

GPU: Tesla T4

* SGT-EEC (5x10 BP it): 62785 parameters, trained 80.05 min on 5G_BG2_k128_n256
* SGT-EEC (5x40 BP it): 62785 parameters, trained 80.05 min on 5G_BG2_k128_n256

### GPU memory (measured on the training code)

decoder | train step peak [MB] (batch) | max train batch | inference peak [MB] (batch)
---|---|---|---
SGT-EEC (5x10 BP it) | 3230.1 (256) | 1024 | 2006.7 (4096)
SGT-EEC (5x40 BP it) | 4315.3 (256) | 512 | 2006.7 (4096)

### 5G_BG2_k128_n256  (n=256, k=128, R=0.5, edges=926)

BLER | 0.5 dB | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|---|---|---|---|---|---|
SGT-EEC (5x10 BP it) | 7.19e-01 | 4.36e-01 | 1.91e-01 | 5.27e-02 | 1.22e-02 | 1.10e-03 | 1.05e-04 | 6.50e-06 | 0.00e+00
SGT-EEC (5x10 BP it) + OSD-2 | 6.02e-01 | 3.36e-01 | 1.36e-01 | 3.71e-02 | 7.39e-03 | 6.51e-04 | 6.39e-05 | 3.50e-06 | 0.00e+00
SGT-EEC (5x40 BP it) | 6.49e-01 | 3.71e-01 | 1.44e-01 | 3.56e-02 | 5.97e-03 | 5.09e-04 | 3.95e-05 | 2.00e-06 | 0.00e+00
SGT-EEC (5x40 BP it) + OSD-2 | 5.83e-01 | 3.09e-01 | 1.23e-01 | 2.69e-02 | 4.71e-03 | 3.64e-04 | 2.50e-05 | 1.50e-06 | 0.00e+00
BP (50 it) | 6.92e-01 | 4.17e-01 | 1.81e-01 | 4.88e-02 | 1.01e-02 | 1.09e-03 | 1.08e-04 | 5.50e-06 | 0.00e+00

BER | 0.5 dB | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|---|---|---|---|---|---|
SGT-EEC (5x10 BP it) | 1.14e-01 | 6.13e-02 | 2.48e-02 | 6.44e-03 | 1.39e-03 | 1.27e-04 | 1.06e-05 | 2.38e-07 | 0.00e+00
SGT-EEC (5x10 BP it) + OSD-2 | 1.31e-01 | 6.71e-02 | 2.69e-02 | 6.37e-03 | 1.27e-03 | 1.24e-04 | 1.07e-05 | 3.24e-07 | 0.00e+00
SGT-EEC (5x40 BP it) | 1.10e-01 | 5.65e-02 | 2.17e-02 | 4.61e-03 | 8.03e-04 | 7.23e-05 | 4.34e-06 | 5.86e-08 | 0.00e+00
SGT-EEC (5x40 BP it) + OSD-2 | 1.27e-01 | 6.24e-02 | 2.47e-02 | 5.01e-03 | 8.94e-04 | 7.16e-05 | 3.85e-06 | 1.64e-07 | 0.00e+00
BP (50 it) | 1.14e-01 | 6.31e-02 | 2.69e-02 | 6.98e-03 | 1.26e-03 | 1.38e-04 | 1.39e-05 | 4.57e-07 | 0.00e+00

Inference profile at Eb/N0 = 2.5 dB (MACs / codeword: SGT-EEC (5x10 BP it) 17,867,896 per GNN call, SGT-EEC (5x40 BP it) 17,867,896 per GNN call; idle GPU power 10.0 W)

decoder [mode] | GPU lat. B=1 [ms] | GPU lat. large B [ms] | GPU throughput [cw/s] | avg GPU power [W] | energy/cw [uJ] | dyn. energy/cw [uJ] | CPU lat. B=1 [ms]
---|---|---|---|---|---|---|---
SGT-EEC (5x10 BP it) [fixed] | 35.329 | 939.32 (B=2048) | 2180 | 10.1 | 4595.13 | 21.79 | 30.10
SGT-EEC (5x10 BP it) [fixed, CUDA graph] | 5.888 | 957.04 (B=2048) | 2140 | 10.0 | 4422.12 | 0.53 | -
SGT-EEC (5x10 BP it) [early-stop] | 4.027 | 78.47 (B=2048) | 26099 | 10.0 | 646.43 | 0.00 | -
SGT-EEC (5x10 BP it) + OSD-2 [early-stop] | 6.348 | 225.92 (B=2048) | 9065 | 10.0 | 2088.58 | 0.00 | -
SGT-EEC (5x40 BP it) [fixed] | 106.789 | 1244.12 (B=2048) | 1646 | 10.1 | 6026.26 | 17.33 | 77.24
SGT-EEC (5x40 BP it) [fixed, CUDA graph] | 19.728 | 1230.30 (B=2048) | 1665 | 10.0 | 5805.57 | 0.00 | -
SGT-EEC (5x40 BP it) [early-stop] | 5.156 | 168.73 (B=2048) | 12138 | 10.0 | 1587.67 | 0.13 | -
SGT-EEC (5x40 BP it) + OSD-2 [early-stop] | 4.214 | 326.54 (B=2048) | 6272 | 10.1 | 3070.14 | 21.10 | -
BP (50 it) [fixed] | 22.534 | 92.82 (B=2048) | 22064 | 10.2 | 449.12 | 7.80 | 13.78
BP (50 it) [fixed, CUDA graph] | 3.456 | 93.63 (B=2048) | 21873 | 10.1 | 449.35 | 3.99 | -
BP (50 it) [early-stop] | 11.671 | 49.81 (B=2048) | 41114 | 10.1 | 441.21 | 1.58 | -
