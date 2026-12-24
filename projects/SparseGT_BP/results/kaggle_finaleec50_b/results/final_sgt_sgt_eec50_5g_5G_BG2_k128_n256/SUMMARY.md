# final_sgt_sgt_eec50_5g_5G_BG2_k128_n256

## final_sgt_sgt_eec50_5g_5G_BG2_k128_n256_5G_BG2_k128_n256

GPU: Tesla T4

* SGT-EEC50 (5x10 BP it): 62785 parameters, trained 80.05 min on 5G_BG2_k128_n256
* SGT-EEC50 (5x40 BP it): 62785 parameters, trained 80.05 min on 5G_BG2_k128_n256

### GPU memory (measured on the training code)

decoder | train step peak [MB] (batch) | max train batch | inference peak [MB] (batch)
---|---|---|---
SGT-EEC50 (5x10 BP it) | 2367.5 (256) | 1024 | 1349.9 (4096)
SGT-EEC50 (5x40 BP it) | 3452.7 (256) | 1024 | 1349.9 (4096)

### 5G_BG2_k128_n256  (n=256, k=128, R=0.5, edges=926)

BLER | 0.5 dB | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB
---|---|---|---|---|---|---|---|---|---|---|
SGT-EEC50 (5x10 BP it) | 7.53e-01 | 4.67e-01 | 2.12e-01 | 5.66e-02 | 1.33e-02 | 1.51e-03 | 1.64e-04 | 1.05e-05 | 1.50e-06 | 0.00e+00
SGT-EEC50 (5x10 BP it) + OSD-2 | 5.96e-01 | 3.31e-01 | 1.35e-01 | 3.54e-02 | 8.16e-03 | 7.95e-04 | 1.02e-04 | 7.00e-06 | 5.00e-07 | 0.00e+00
SGT-EEC50 (5x40 BP it) | 6.50e-01 | 3.66e-01 | 1.48e-01 | 3.25e-02 | 5.70e-03 | 5.14e-04 | 3.60e-05 | 2.50e-06 | 0.00e+00 | -
SGT-EEC50 (5x40 BP it) + OSD-2 | 5.77e-01 | 3.08e-01 | 1.20e-01 | 2.52e-02 | 4.35e-03 | 3.67e-04 | 2.60e-05 | 2.50e-06 | 0.00e+00 | -
BP (50 it) | 6.92e-01 | 4.17e-01 | 1.81e-01 | 4.88e-02 | 1.01e-02 | 1.08e-03 | 1.08e-04 | 5.50e-06 | 0.00e+00 | -

BER | 0.5 dB | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB
---|---|---|---|---|---|---|---|---|---|---|
SGT-EEC50 (5x10 BP it) | 1.16e-01 | 6.42e-02 | 2.58e-02 | 6.79e-03 | 1.44e-03 | 1.57e-04 | 1.81e-05 | 1.00e-06 | 6.64e-08 | 0.00e+00
SGT-EEC50 (5x10 BP it) + OSD-2 | 1.33e-01 | 6.86e-02 | 2.70e-02 | 6.46e-03 | 1.52e-03 | 1.50e-04 | 1.83e-05 | 8.36e-07 | 6.25e-08 | 0.00e+00
SGT-EEC50 (5x40 BP it) | 1.10e-01 | 5.69e-02 | 2.23e-02 | 4.33e-03 | 7.65e-04 | 7.92e-05 | 4.77e-06 | 1.44e-07 | 0.00e+00 | -
SGT-EEC50 (5x40 BP it) + OSD-2 | 1.28e-01 | 6.41e-02 | 2.42e-02 | 4.82e-03 | 8.54e-04 | 7.34e-05 | 4.67e-06 | 3.08e-07 | 0.00e+00 | -
BP (50 it) | 1.14e-01 | 6.31e-02 | 2.69e-02 | 6.98e-03 | 1.26e-03 | 1.39e-04 | 1.36e-05 | 4.53e-07 | 0.00e+00 | -

Inference profile at Eb/N0 = 2.5 dB (MACs / codeword: SGT-EEC50 (5x10 BP it) 9,054,328 per GNN call, SGT-EEC50 (5x40 BP it) 9,054,328 per GNN call; idle GPU power 9.9 W)

decoder [mode] | GPU lat. B=1 [ms] | GPU lat. large B [ms] | GPU throughput [cw/s] | avg GPU power [W] | energy/cw [uJ] | dyn. energy/cw [uJ] | CPU lat. B=1 [ms]
---|---|---|---|---|---|---|---
SGT-EEC50 (5x10 BP it) [fixed] | 36.756 | 585.26 (B=2048) | 3499 | 9.9 | 2806.42 | 6.19 | 31.49
SGT-EEC50 (5x10 BP it) [fixed, CUDA graph] | 5.685 | 654.57 (B=2048) | 3129 | 9.9 | 2967.19 | 0.00 | -
SGT-EEC50 (5x10 BP it) [early-stop] | 4.100 | 72.83 (B=2048) | 28119 | 10.1 | 634.38 | 8.44 | -
SGT-EEC50 (5x10 BP it) + OSD-2 [early-stop] | 6.453 | 225.85 (B=2048) | 9068 | 9.9 | 2148.61 | 3.56 | -
SGT-EEC50 (5x40 BP it) [fixed] | 111.979 | 886.00 (B=2048) | 2312 | 9.9 | 4215.25 | 0.00 | 81.26
SGT-EEC50 (5x40 BP it) [fixed, CUDA graph] | 19.760 | 910.68 (B=2048) | 2249 | 10.0 | 4209.64 | 46.49 | -
SGT-EEC50 (5x40 BP it) [early-stop] | 5.618 | 179.96 (B=2048) | 11381 | 10.1 | 1766.22 | 30.01 | -
SGT-EEC50 (5x40 BP it) + OSD-2 [early-stop] | 4.406 | 327.21 (B=2048) | 6259 | 9.8 | 3099.61 | 0.00 | -
BP (50 it) [fixed] | 23.419 | 89.90 (B=2048) | 22780 | 9.9 | 419.87 | 0.36 | 15.05
BP (50 it) [fixed, CUDA graph] | 3.424 | 90.32 (B=2048) | 22674 | 10.0 | 427.89 | 5.24 | -
BP (50 it) [early-stop] | 12.388 | 51.78 (B=2048) | 39555 | 9.9 | 431.35 | 0.00 | -
