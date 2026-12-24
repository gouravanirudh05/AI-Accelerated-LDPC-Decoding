# final_sgt_sgt_eec_5g_5G_BG2_k64_n128

## final_sgt_sgt_eec_5g_5G_BG2_k64_n128_5G_BG2_k64_n128

GPU: Tesla T4

* SGT-EEC (5x10 BP it): 62785 parameters, trained 80.18 min on 5G_BG2_k64_n128
* SGT-EEC (5x40 BP it): 62785 parameters, trained 80.18 min on 5G_BG2_k64_n128

### GPU memory (measured on the training code)

decoder | train step peak [MB] (batch) | max train batch | inference peak [MB] (batch)
---|---|---|---
SGT-EEC (5x10 BP it) | 1630.7 (256) | 2048 | 1610.2 (4096)
SGT-EEC (5x40 BP it) | 2173.3 (256) | 1024 | 1610.2 (4096)

### 5G_BG2_k64_n128  (n=128, k=64, R=0.5, edges=463)

BLER | 0.5 dB | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB | 5.5 dB
---|---|---|---|---|---|---|---|---|---|---|---|
SGT-EEC (5x10 BP it) | 6.58e-01 | 4.52e-01 | 2.63e-01 | 1.26e-01 | 4.03e-02 | 1.20e-02 | 2.18e-03 | 3.30e-04 | 3.57e-05 | 5.33e-06 | 0.00e+00
SGT-EEC (5x10 BP it) + OSD-2 | 4.99e-01 | 3.27e-01 | 1.68e-01 | 7.64e-02 | 2.43e-02 | 5.81e-03 | 1.10e-03 | 1.45e-04 | 1.53e-05 | 1.33e-06 | 0.00e+00
SGT-EEC (5x40 BP it) | 6.26e-01 | 4.17e-01 | 2.29e-01 | 1.07e-01 | 2.88e-02 | 8.54e-03 | 1.32e-03 | 1.65e-04 | 1.23e-05 | 1.33e-06 | 0.00e+00
SGT-EEC (5x40 BP it) + OSD-2 | 4.94e-01 | 3.12e-01 | 1.58e-01 | 6.64e-02 | 1.83e-02 | 4.48e-03 | 6.49e-04 | 7.22e-05 | 6.00e-06 | 1.67e-06 | 3.33e-07
BP (50 it) | 6.72e-01 | 4.69e-01 | 2.72e-01 | 1.36e-01 | 4.22e-02 | 1.50e-02 | 2.85e-03 | 5.30e-04 | 6.49e-05 | 1.03e-05 | 6.66e-07

BER | 0.5 dB | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB | 5.5 dB
---|---|---|---|---|---|---|---|---|---|---|---|
SGT-EEC (5x10 BP it) | 1.22e-01 | 7.84e-02 | 4.30e-02 | 2.05e-02 | 5.89e-03 | 1.99e-03 | 2.97e-04 | 4.31e-05 | 5.05e-06 | 7.49e-07 | 0.00e+00
SGT-EEC (5x10 BP it) + OSD-2 | 1.25e-01 | 7.81e-02 | 4.04e-02 | 1.79e-02 | 5.57e-03 | 1.30e-03 | 2.40e-04 | 3.13e-05 | 3.32e-06 | 2.29e-07 | 0.00e+00
SGT-EEC (5x40 BP it) | 1.20e-01 | 7.52e-02 | 3.99e-02 | 1.81e-02 | 4.89e-03 | 1.47e-03 | 2.08e-04 | 2.61e-05 | 2.10e-06 | 1.46e-07 | 0.00e+00
SGT-EEC (5x40 BP it) + OSD-2 | 1.24e-01 | 7.54e-02 | 3.86e-02 | 1.55e-02 | 4.20e-03 | 1.01e-03 | 1.42e-04 | 1.59e-05 | 1.47e-06 | 1.82e-07 | 4.16e-08
BP (50 it) | 1.24e-01 | 8.27e-02 | 4.72e-02 | 2.36e-02 | 7.27e-03 | 2.49e-03 | 4.56e-04 | 9.14e-05 | 1.05e-05 | 1.70e-06 | 7.81e-08

Inference profile at Eb/N0 = 3.0 dB (MACs / codeword: SGT-EEC (5x10 BP it) 8,933,948 per GNN call, SGT-EEC (5x40 BP it) 8,933,948 per GNN call; idle GPU power 42.5 W)

decoder [mode] | GPU lat. B=1 [ms] | GPU lat. large B [ms] | GPU throughput [cw/s] | avg GPU power [W] | energy/cw [uJ] | dyn. energy/cw [uJ] | CPU lat. B=1 [ms]
---|---|---|---|---|---|---|---
SGT-EEC (5x10 BP it) [fixed] | 42.046 | 998.65 (B=4096) | 4102 | 31.6 | 7489.70 | 0.00 | 31.86
SGT-EEC (5x10 BP it) [fixed, CUDA graph] | 5.383 | 921.08 (B=4096) | 4447 | 66.9 | 14069.50 | 5135.24 | -
SGT-EEC (5x10 BP it) [early-stop] | 4.626 | 87.03 (B=4096) | 47066 | 67.6 | 4957.61 | 1841.62 | -
SGT-EEC (5x10 BP it) + OSD-2 [early-stop] | 4.120 | 170.87 (B=4096) | 23971 | 66.6 | 11394.30 | 4125.84 | -
SGT-EEC (5x40 BP it) [fixed] | 131.366 | 1264.65 (B=4096) | 3239 | 38.8 | 11151.91 | 0.00 | 92.53
SGT-EEC (5x40 BP it) [fixed, CUDA graph] | 19.213 | 1234.52 (B=4096) | 3318 | 66.5 | 17880.91 | 6450.25 | -
SGT-EEC (5x40 BP it) [early-stop] | 6.338 | 216.53 (B=4096) | 18917 | 65.3 | 12752.77 | 4450.53 | -
SGT-EEC (5x40 BP it) + OSD-2 [early-stop] | 5.506 | 292.62 (B=4096) | 13998 | 64.8 | 18444.77 | 6347.85 | -
BP (50 it) [fixed] | 25.975 | 92.35 (B=4096) | 44355 | 35.5 | 981.83 | 0.00 | 15.95
BP (50 it) [fixed, CUDA graph] | 3.353 | 93.15 (B=4096) | 43973 | 34.0 | 578.92 | 0.00 | -
BP (50 it) [early-stop] | 4.982 | 60.23 (B=4096) | 68007 | 35.0 | 1812.44 | 0.00 | -
