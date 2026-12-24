# final_sgt_sgt_eec50_5g_5G_BG2_k256_n512

## final_sgt_sgt_eec50_5g_5G_BG2_k256_n512_5G_BG2_k256_n512

GPU: Tesla T4

* SGT-EEC50 (5x10 BP it): 62785 parameters, trained 80.13 min on 5G_BG2_k256_n512
* SGT-EEC50 (5x40 BP it): 62785 parameters, trained 80.13 min on 5G_BG2_k256_n512

### GPU memory (measured on the training code)

decoder | train step peak [MB] (batch) | max train batch | inference peak [MB] (batch)
---|---|---|---
SGT-EEC50 (5x10 BP it) | 4575.1 (256) | 512 | 1354.6 (4096)
SGT-EEC50 (5x40 BP it) | 6787.6 (256) | 512 | 1354.6 (4096)

### 5G_BG2_k256_n512  (n=512, k=256, R=0.5, edges=1888)

BLER | 0.5 dB | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB
---|---|---|---|---|---|---|---|---|
SGT-EEC50 (5x10 BP it) | 7.92e-01 | 4.17e-01 | 1.22e-01 | 1.25e-02 | 8.49e-04 | 5.60e-05 | 2.00e-06 | 0.00e+00
SGT-EEC50 (5x10 BP it) + OSD-2 | 7.01e-01 | 3.41e-01 | 8.11e-02 | 8.97e-03 | 5.49e-04 | 2.70e-05 | 2.00e-06 | 0.00e+00
SGT-EEC50 (5x40 BP it) | 6.77e-01 | 3.13e-01 | 5.37e-02 | 4.88e-03 | 2.47e-04 | 1.60e-05 | 0.00e+00 | -
SGT-EEC50 (5x40 BP it) + OSD-2 | 6.33e-01 | 2.94e-01 | 4.82e-02 | 4.42e-03 | 2.21e-04 | 1.20e-05 | 0.00e+00 | -
BP (50 it) | 7.03e-01 | 3.38e-01 | 7.81e-02 | 8.97e-03 | 5.11e-04 | 3.40e-05 | 0.00e+00 | -

BER | 0.5 dB | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB
---|---|---|---|---|---|---|---|---|
SGT-EEC50 (5x10 BP it) | 1.07e-01 | 5.06e-02 | 1.19e-02 | 1.19e-03 | 7.81e-05 | 3.65e-06 | 5.47e-08 | 0.00e+00
SGT-EEC50 (5x10 BP it) + OSD-2 | 1.44e-01 | 6.52e-02 | 1.40e-02 | 1.43e-03 | 8.70e-05 | 3.31e-06 | 4.69e-08 | 0.00e+00
SGT-EEC50 (5x40 BP it) | 9.91e-02 | 4.27e-02 | 6.79e-03 | 5.85e-04 | 2.85e-05 | 1.14e-06 | 0.00e+00 | -
SGT-EEC50 (5x40 BP it) + OSD-2 | 1.35e-01 | 5.90e-02 | 8.89e-03 | 8.01e-04 | 3.59e-05 | 1.01e-06 | 0.00e+00 | -
BP (50 it) | 1.01e-01 | 4.66e-02 | 9.34e-03 | 1.07e-03 | 5.75e-05 | 2.25e-06 | 0.00e+00 | -

Inference profile at Eb/N0 = 2.0 dB (MACs / codeword: SGT-EEC50 (5x10 BP it) 17,190,272 per GNN call, SGT-EEC50 (5x40 BP it) 17,190,272 per GNN call; idle GPU power 67.0 W)

decoder [mode] | GPU lat. B=1 [ms] | GPU lat. large B [ms] | GPU throughput [cw/s] | avg GPU power [W] | energy/cw [uJ] | dyn. energy/cw [uJ] | CPU lat. B=1 [ms]
---|---|---|---|---|---|---|---
SGT-EEC50 (5x10 BP it) [fixed] | 38.591 | 573.21 (B=1024) | 1786 | 57.5 | 33079.64 | 0.00 | 45.83
SGT-EEC50 (5x10 BP it) [fixed, CUDA graph] | 6.199 | 595.63 (B=1024) | 1719 | 67.7 | 39660.24 | 404.98 | -
SGT-EEC50 (5x10 BP it) [early-stop] | 6.591 | 93.27 (B=1024) | 10979 | 37.5 | 3422.82 | 0.00 | -
SGT-EEC50 (5x10 BP it) + OSD-2 [early-stop] | 5.161 | 403.31 (B=1024) | 2539 | 67.2 | 27234.60 | 71.32 | -
SGT-EEC50 (5x40 BP it) [fixed] | 122.715 | 883.59 (B=1024) | 1159 | 66.9 | 58493.16 | 0.00 | 101.22
SGT-EEC50 (5x40 BP it) [fixed, CUDA graph] | 19.899 | 898.19 (B=1024) | 1140 | 49.8 | 43167.27 | 0.00 | -
SGT-EEC50 (5x40 BP it) [early-stop] | 8.807 | 191.34 (B=1024) | 5352 | 34.4 | 6883.48 | 0.00 | -
SGT-EEC50 (5x40 BP it) + OSD-2 [early-stop] | 6.129 | 490.10 (B=1024) | 2089 | 66.7 | 35269.34 | 0.00 | -
BP (50 it) [fixed] | 25.013 | 91.81 (B=1024) | 11153 | 67.3 | 6053.41 | 31.86 | 17.95
BP (50 it) [fixed, CUDA graph] | 3.489 | 92.33 (B=1024) | 11091 | 60.7 | 5489.28 | 0.00 | -
BP (50 it) [early-stop] | 6.201 | 55.12 (B=1024) | 18579 | 65.7 | 3758.27 | 0.00 | -
