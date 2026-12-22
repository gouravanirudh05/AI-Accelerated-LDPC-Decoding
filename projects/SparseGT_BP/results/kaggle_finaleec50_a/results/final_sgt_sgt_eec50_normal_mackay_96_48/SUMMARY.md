# final_sgt_sgt_eec50_normal_mackay_96_48

## final_sgt_sgt_eec50_normal_mackay_96_48_mackay_96_48

GPU: Tesla T4

* SGT-EEC50 (5x10 BP it): 59713 parameters, trained 80.12 min on mackay_96_48
* SGT-EEC50 (5x40 BP it): 59713 parameters, trained 80.12 min on mackay_96_48

### GPU memory (measured on the training code)

decoder | train step peak [MB] (batch) | max train batch | inference peak [MB] (batch)
---|---|---|---
SGT-EEC50 (5x10 BP it) | 724.7 (256) | 4096 | 666.1 (4096)
SGT-EEC50 (5x40 BP it) | 1062.2 (256) | 2048 | 666.1 (4096)

### mackay_96_48  (n=96, k=48, R=0.5, edges=288)

BLER | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB | 5.5 dB | 6.0 dB | 6.5 dB
---|---|---|---|---|---|---|---|---|---|---|---|---|
SGT-EEC50 (5x10 BP it) | 5.65e-01 | 3.76e-01 | 2.02e-01 | 8.91e-02 | 3.05e-02 | 8.95e-03 | 2.10e-03 | 3.63e-04 | 5.55e-05 | 9.66e-06 | 4.00e-06 | 0.00e+00
SGT-EEC50 (5x10 BP it) + OSD-2 | 2.83e-01 | 1.63e-01 | 7.42e-02 | 3.30e-02 | 8.95e-03 | 2.61e-03 | 6.66e-04 | 1.31e-04 | 2.56e-05 | 9.99e-06 | 2.33e-06 | 6.66e-07
SGT-EEC50 (5x40 BP it) | 5.33e-01 | 3.43e-01 | 1.77e-01 | 7.47e-02 | 2.59e-02 | 6.47e-03 | 1.48e-03 | 2.65e-04 | 3.45e-05 | 9.66e-06 | 2.00e-06 | 1.33e-06
SGT-EEC50 (5x40 BP it) + OSD-2 | 2.82e-01 | 1.59e-01 | 7.54e-02 | 3.05e-02 | 8.95e-03 | 2.37e-03 | 6.10e-04 | 9.50e-05 | 2.43e-05 | 7.66e-06 | 1.67e-06 | 9.99e-07
BP (50 it) | 5.84e-01 | 3.85e-01 | 2.12e-01 | 9.86e-02 | 3.64e-02 | 1.28e-02 | 3.30e-03 | 7.18e-04 | 1.48e-04 | 2.60e-05 | 6.99e-06 | 1.67e-06

BER | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB | 5.5 dB | 6.0 dB | 6.5 dB
---|---|---|---|---|---|---|---|---|---|---|---|---|
SGT-EEC50 (5x10 BP it) | 7.04e-02 | 4.33e-02 | 2.17e-02 | 9.62e-03 | 3.26e-03 | 8.80e-04 | 1.84e-04 | 2.92e-05 | 3.78e-06 | 6.66e-07 | 3.05e-07 | 0.00e+00
SGT-EEC50 (5x10 BP it) + OSD-2 | 5.60e-02 | 3.15e-02 | 1.36e-02 | 5.96e-03 | 1.59e-03 | 4.05e-04 | 9.65e-05 | 1.59e-05 | 2.66e-06 | 8.74e-07 | 1.67e-07 | 5.55e-08
SGT-EEC50 (5x40 BP it) | 6.86e-02 | 4.16e-02 | 1.99e-02 | 8.31e-03 | 2.77e-03 | 6.93e-04 | 1.37e-04 | 2.25e-05 | 2.79e-06 | 6.87e-07 | 1.53e-07 | 1.32e-07
SGT-EEC50 (5x40 BP it) + OSD-2 | 5.63e-02 | 3.05e-02 | 1.39e-02 | 5.41e-03 | 1.64e-03 | 3.72e-04 | 8.62e-05 | 1.09e-05 | 2.35e-06 | 5.90e-07 | 1.25e-07 | 1.11e-07
BP (50 it) | 7.06e-02 | 4.43e-02 | 2.31e-02 | 1.07e-02 | 3.79e-03 | 1.24e-03 | 3.07e-04 | 6.39e-05 | 1.10e-05 | 1.86e-06 | 5.27e-07 | 1.04e-07

Inference profile at Eb/N0 = 4.0 dB (MACs / codeword: SGT-EEC50 (5x10 BP it) 2,858,112 per GNN call, SGT-EEC50 (5x40 BP it) 2,858,112 per GNN call; idle GPU power 30.0 W)

decoder [mode] | GPU lat. B=1 [ms] | GPU lat. large B [ms] | GPU throughput [cw/s] | avg GPU power [W] | energy/cw [uJ] | dyn. energy/cw [uJ] | CPU lat. B=1 [ms]
---|---|---|---|---|---|---|---
SGT-EEC50 (5x10 BP it) [fixed] | 35.958 | 338.78 (B=4096) | 12090 | 67.1 | 5250.56 | 2898.17 | 27.98
SGT-EEC50 (5x10 BP it) [fixed, CUDA graph] | 4.702 | 344.31 (B=4096) | 11896 | 66.4 | 5265.91 | 2883.94 | -
SGT-EEC50 (5x10 BP it) [early-stop] | 2.072 | 60.20 (B=4096) | 68042 | 32.0 | 1810.05 | 108.15 | -
SGT-EEC50 (5x10 BP it) + OSD-2 [early-stop] | 2.184 | 108.55 (B=4096) | 37734 | 31.4 | 1086.76 | 45.82 | -
SGT-EEC50 (5x40 BP it) [fixed] | 108.557 | 522.17 (B=4096) | 7844 | 65.7 | 7781.32 | 4222.19 | 76.68
SGT-EEC50 (5x40 BP it) [fixed, CUDA graph] | 17.366 | 524.34 (B=4096) | 7812 | 66.1 | 7362.75 | 4015.18 | -
SGT-EEC50 (5x40 BP it) [early-stop] | 1.297 | 169.05 (B=4096) | 24229 | 32.6 | 1223.44 | 96.49 | -
SGT-EEC50 (5x40 BP it) + OSD-2 [early-stop] | 2.123 | 211.13 (B=4096) | 19400 | 31.2 | 6516.07 | 232.51 | -
BP (50 it) [fixed] | 22.830 | 54.98 (B=4096) | 74497 | 49.7 | 1218.54 | 481.84 | 12.66
BP (50 it) [fixed, CUDA graph] | 3.847 | 54.70 (B=4096) | 74875 | 68.3 | 625.21 | 350.26 | -
BP (50 it) [early-stop] | 0.956 | 42.42 (B=4096) | 96565 | 31.8 | 1271.89 | 71.30 | -
