# final_sgt_sgt_eec50_5g_5G_BG1_k1056_n1408

## final_sgt_sgt_eec50_5g_5G_BG1_k1056_n1408_5G_BG1_k1056_n1408

GPU: Tesla T4

* SGT-EEC50 (5x10 BP it): 63809 parameters, trained 80.31 min on 5G_BG1_k1056_n1408
* SGT-EEC50 (5x40 BP it): 63809 parameters, trained 80.31 min on 5G_BG1_k1056_n1408

### GPU memory (measured on the training code)

decoder | train step peak [MB] (batch) | max train batch | inference peak [MB] (batch)
---|---|---|---
SGT-EEC50 (5x10 BP it) | 1670.5 (32) | 256 | 1190.6 (1024)
SGT-EEC50 (5x40 BP it) | 2528.3 (32) | 128 | 1190.6 (1024)

### 5G_BG1_k1056_n1408  (n=1408, k=1056, R=0.75, edges=5856)

BLER | 2.0 dB | 2.2 dB | 2.5 dB | 2.8 dB | 3.0 dB | 3.2 dB | 3.5 dB | 3.8 dB | 4.0 dB
---|---|---|---|---|---|---|---|---|---|
SGT-EEC50 (5x10 BP it) | 7.52e-01 | 4.36e-01 | 1.36e-01 | 2.47e-02 | 2.50e-03 | 2.96e-04 | 3.80e-05 | 1.20e-05 | 0.00e+00
SGT-EEC50 (5x10 BP it) + OSD-2 | 6.31e-01 | 3.46e-01 | 9.05e-02 | 1.78e-02 | 1.86e-03 | 2.60e-04 | 2.80e-05 | 8.00e-06 | 0.00e+00
SGT-EEC50 (5x40 BP it) | 5.72e-01 | 2.46e-01 | 5.47e-02 | 6.30e-03 | 4.13e-04 | 4.20e-05 | 6.00e-06 | 0.00e+00 | -
SGT-EEC50 (5x40 BP it) + OSD-2 | 5.61e-01 | 2.42e-01 | 5.27e-02 | 5.92e-03 | 4.03e-04 | 3.60e-05 | 6.00e-06 | 0.00e+00 | -
BP (50 it) | 6.05e-01 | 2.95e-01 | 6.77e-02 | 9.49e-03 | 8.42e-04 | 7.80e-05 | 1.20e-05 | 2.00e-06 | 0.00e+00

BER | 2.0 dB | 2.2 dB | 2.5 dB | 2.8 dB | 3.0 dB | 3.2 dB | 3.5 dB | 3.8 dB | 4.0 dB
---|---|---|---|---|---|---|---|---|---|
SGT-EEC50 (5x10 BP it) | 3.44e-02 | 1.66e-02 | 4.27e-03 | 6.84e-04 | 6.63e-05 | 7.36e-06 | 7.31e-07 | 3.88e-07 | 0.00e+00
SGT-EEC50 (5x10 BP it) + OSD-2 | 4.90e-02 | 2.35e-02 | 5.37e-03 | 9.64e-04 | 8.95e-05 | 9.98e-06 | 8.56e-07 | 3.92e-07 | 0.00e+00
SGT-EEC50 (5x40 BP it) | 3.04e-02 | 1.15e-02 | 2.36e-03 | 2.65e-04 | 1.59e-05 | 1.54e-06 | 2.92e-07 | 0.00e+00 | -
SGT-EEC50 (5x40 BP it) + OSD-2 | 4.51e-02 | 1.73e-02 | 3.50e-03 | 3.75e-04 | 2.28e-05 | 1.71e-06 | 3.65e-07 | 0.00e+00 | -
BP (50 it) | 3.18e-02 | 1.32e-02 | 2.86e-03 | 3.68e-04 | 2.78e-05 | 2.04e-06 | 3.18e-07 | 1.33e-08 | 0.00e+00

Inference profile at Eb/N0 = 3.25 dB (MACs / codeword: SGT-EEC50 (5x10 BP it) 46,054,272 per GNN call, SGT-EEC50 (5x40 BP it) 46,054,272 per GNN call; idle GPU power 66.6 W)

decoder [mode] | GPU lat. B=1 [ms] | GPU lat. large B [ms] | GPU throughput [cw/s] | avg GPU power [W] | energy/cw [uJ] | dyn. energy/cw [uJ] | CPU lat. B=1 [ms]
---|---|---|---|---|---|---|---
SGT-EEC50 (5x10 BP it) [fixed] | 37.262 | 803.00 (B=512) | 638 | 64.7 | 102114.96 | 0.00 | 73.56
SGT-EEC50 (5x10 BP it) [fixed, CUDA graph] | 7.173 | 814.99 (B=512) | 628 | 65.1 | 103441.89 | 0.00 | -
SGT-EEC50 (5x10 BP it) [early-stop] | 5.349 | 79.61 (B=512) | 6432 | 65.7 | 8315.73 | 0.00 | -
SGT-EEC50 (5x10 BP it) + OSD-2 [early-stop] | 7.132 | 64.67 (B=512) | 7917 | 66.0 | 8647.92 | 0.00 | -
SGT-EEC50 (5x40 BP it) [fixed] | 118.600 | 1282.26 (B=512) | 399 | 66.1 | 165396.48 | 0.00 | 169.52
SGT-EEC50 (5x40 BP it) [fixed, CUDA graph] | 20.818 | 1286.69 (B=512) | 398 | 57.8 | 145509.77 | 0.00 | -
SGT-EEC50 (5x40 BP it) [early-stop] | 6.181 | 39.10 (B=512) | 13096 | 65.2 | 5093.94 | 0.00 | -
SGT-EEC50 (5x40 BP it) + OSD-2 [early-stop] | 6.168 | 40.12 (B=512) | 12760 | 64.7 | 5125.49 | 0.00 | -
BP (50 it) [fixed] | 22.918 | 147.81 (B=512) | 3464 | 65.6 | 18933.71 | 0.00 | 29.79
BP (50 it) [fixed, CUDA graph] | 3.512 | 147.28 (B=512) | 3476 | 65.4 | 18785.16 | 0.00 | -
BP (50 it) [early-stop] | 5.147 | 34.89 (B=512) | 14677 | 64.9 | 4585.74 | 0.00 | -
