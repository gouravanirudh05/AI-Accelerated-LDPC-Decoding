# final_sgt_sgt_eec_5g_5G_BG1_k1056_n1408

## final_sgt_sgt_eec_5g_5G_BG1_k1056_n1408_5G_BG1_k1056_n1408

GPU: Tesla T4

* SGT-EEC (5x10 BP it): 63809 parameters, trained 80.26 min on 5G_BG1_k1056_n1408
* SGT-EEC (5x40 BP it): 63809 parameters, trained 80.26 min on 5G_BG1_k1056_n1408

### GPU memory (measured on the training code)

decoder | train step peak [MB] (batch) | max train batch | inference peak [MB] (batch)
---|---|---|---
SGT-EEC (5x10 BP it) | 2209.0 (32) | 128 | 1638.2 (1024)
SGT-EEC (5x40 BP it) | 3066.8 (32) | 128 | 1638.2 (1024)

### 5G_BG1_k1056_n1408  (n=1408, k=1056, R=0.75, edges=5856)

BLER | 2.0 dB | 2.2 dB | 2.5 dB | 2.8 dB | 3.0 dB | 3.2 dB | 3.5 dB | 3.8 dB | 4.0 dB
---|---|---|---|---|---|---|---|---|---|
SGT-EEC (5x10 BP it) | 7.21e-01 | 4.10e-01 | 1.20e-01 | 2.56e-02 | 2.79e-03 | 2.94e-04 | 4.00e-05 | 1.20e-05 | 0.00e+00
SGT-EEC (5x10 BP it) + OSD-2 | 6.15e-01 | 3.28e-01 | 8.46e-02 | 1.64e-02 | 1.51e-03 | 1.98e-04 | 2.00e-05 | 2.00e-06 | 0.00e+00
SGT-EEC (5x40 BP it) | 5.51e-01 | 2.36e-01 | 4.93e-02 | 5.92e-03 | 4.26e-04 | 2.80e-05 | 6.00e-06 | 0.00e+00 | -
SGT-EEC (5x40 BP it) + OSD-2 | 5.31e-01 | 2.27e-01 | 4.69e-02 | 5.53e-03 | 3.85e-04 | 2.60e-05 | 4.00e-06 | 0.00e+00 | -
BP (50 it) | 6.05e-01 | 2.95e-01 | 6.77e-02 | 9.49e-03 | 8.42e-04 | 7.40e-05 | 1.20e-05 | 2.00e-06 | 0.00e+00

BER | 2.0 dB | 2.2 dB | 2.5 dB | 2.8 dB | 3.0 dB | 3.2 dB | 3.5 dB | 3.8 dB | 4.0 dB
---|---|---|---|---|---|---|---|---|---|
SGT-EEC (5x10 BP it) | 3.46e-02 | 1.69e-02 | 4.13e-03 | 7.15e-04 | 7.78e-05 | 6.72e-06 | 1.14e-06 | 4.07e-07 | 0.00e+00
SGT-EEC (5x10 BP it) + OSD-2 | 4.80e-02 | 2.31e-02 | 5.15e-03 | 9.58e-04 | 8.52e-05 | 9.40e-06 | 1.39e-06 | 3.41e-08 | 0.00e+00
SGT-EEC (5x40 BP it) | 3.00e-02 | 1.18e-02 | 2.24e-03 | 2.82e-04 | 1.76e-05 | 9.30e-07 | 2.97e-07 | 0.00e+00 | -
SGT-EEC (5x40 BP it) + OSD-2 | 4.30e-02 | 1.69e-02 | 3.07e-03 | 3.80e-04 | 2.21e-05 | 1.25e-06 | 3.75e-07 | 0.00e+00 | -
BP (50 it) | 3.18e-02 | 1.32e-02 | 2.86e-03 | 3.68e-04 | 2.77e-05 | 2.01e-06 | 3.22e-07 | 1.33e-08 | 0.00e+00

Inference profile at Eb/N0 = 3.25 dB (MACs / codeword: SGT-EEC (5x10 BP it) 90,585,984 per GNN call, SGT-EEC (5x40 BP it) 90,585,984 per GNN call; idle GPU power 65.7 W)

decoder [mode] | GPU lat. B=1 [ms] | GPU lat. large B [ms] | GPU throughput [cw/s] | avg GPU power [W] | energy/cw [uJ] | dyn. energy/cw [uJ] | CPU lat. B=1 [ms]
---|---|---|---|---|---|---|---
SGT-EEC (5x10 BP it) [fixed] | 35.362 | 1152.55 (B=512) | 444 | 67.1 | 151608.98 | 3151.21 | 84.40
SGT-EEC (5x10 BP it) [fixed, CUDA graph] | 7.714 | 1173.35 (B=512) | 436 | 63.9 | 146595.21 | 0.00 | -
SGT-EEC (5x10 BP it) [early-stop] | 5.777 | 84.50 (B=512) | 6059 | 65.0 | 8290.31 | 0.00 | -
SGT-EEC (5x10 BP it) + OSD-2 [early-stop] | 7.108 | 80.78 (B=512) | 6338 | 66.6 | 9882.84 | 143.77 | -
SGT-EEC (5x40 BP it) [fixed] | 112.025 | 1658.15 (B=512) | 309 | 66.2 | 215279.30 | 1743.57 | 170.97
SGT-EEC (5x40 BP it) [fixed, CUDA graph] | 21.395 | 1663.90 (B=512) | 308 | 66.3 | 215671.39 | 2215.78 | -
SGT-EEC (5x40 BP it) [early-stop] | 5.958 | 39.26 (B=512) | 13041 | 66.5 | 5229.37 | 63.08 | -
SGT-EEC (5x40 BP it) + OSD-2 [early-stop] | 6.314 | 40.56 (B=512) | 12623 | 65.1 | 5155.65 | 0.00 | -
BP (50 it) [fixed] | 22.493 | 150.00 (B=512) | 3413 | 66.4 | 19437.33 | 202.84 | 28.44
BP (50 it) [fixed, CUDA graph] | 3.515 | 149.44 (B=512) | 3426 | 66.0 | 19266.38 | 91.49 | -
BP (50 it) [early-stop] | 4.840 | 35.15 (B=512) | 14567 | 66.8 | 4778.68 | 79.57 | -
