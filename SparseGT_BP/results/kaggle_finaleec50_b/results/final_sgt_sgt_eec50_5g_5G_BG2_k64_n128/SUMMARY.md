# final_sgt_sgt_eec50_5g_5G_BG2_k64_n128

## final_sgt_sgt_eec50_5g_5G_BG2_k64_n128_5G_BG2_k64_n128

GPU: Tesla T4

* SGT-EEC50 (5x10 BP it): 62785 parameters, trained 80.13 min on 5G_BG2_k64_n128
* SGT-EEC50 (5x40 BP it): 62785 parameters, trained 80.13 min on 5G_BG2_k64_n128

### GPU memory (measured on the training code)

decoder | train step peak [MB] (batch) | max train batch | inference peak [MB] (batch)
---|---|---|---
SGT-EEC50 (5x10 BP it) | 1182.1 (256) | 2048 | 1078.1 (4096)
SGT-EEC50 (5x40 BP it) | 1724.7 (256) | 2048 | 1078.1 (4096)

### 5G_BG2_k64_n128  (n=128, k=64, R=0.5, edges=463)

BLER | 0.5 dB | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB | 5.5 dB
---|---|---|---|---|---|---|---|---|---|---|---|
SGT-EEC50 (5x10 BP it) | 6.84e-01 | 4.87e-01 | 2.86e-01 | 1.40e-01 | 4.13e-02 | 1.60e-02 | 2.83e-03 | 5.55e-04 | 8.16e-05 | 1.17e-05 | 1.33e-06
SGT-EEC50 (5x10 BP it) + OSD-2 | 4.89e-01 | 3.10e-01 | 1.69e-01 | 7.18e-02 | 2.39e-02 | 7.39e-03 | 1.45e-03 | 2.63e-04 | 4.33e-05 | 6.00e-06 | 1.33e-06
SGT-EEC50 (5x40 BP it) | 6.29e-01 | 4.20e-01 | 2.35e-01 | 1.06e-01 | 2.83e-02 | 8.79e-03 | 1.37e-03 | 1.84e-04 | 2.26e-05 | 2.33e-06 | 9.99e-07
SGT-EEC50 (5x40 BP it) + OSD-2 | 4.84e-01 | 2.97e-01 | 1.53e-01 | 6.45e-02 | 1.92e-02 | 4.44e-03 | 9.22e-04 | 1.10e-04 | 1.87e-05 | 2.66e-06 | 0.00e+00
BP (50 it) | 6.72e-01 | 4.69e-01 | 2.72e-01 | 1.36e-01 | 4.22e-02 | 1.50e-02 | 2.85e-03 | 5.35e-04 | 6.71e-05 | 1.03e-05 | 9.99e-07

BER | 0.5 dB | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB | 5.5 dB
---|---|---|---|---|---|---|---|---|---|---|---|
SGT-EEC50 (5x10 BP it) | 1.24e-01 | 8.03e-02 | 4.47e-02 | 2.17e-02 | 6.41e-03 | 2.46e-03 | 4.25e-04 | 8.11e-05 | 1.30e-05 | 1.82e-06 | 2.08e-07
SGT-EEC50 (5x10 BP it) + OSD-2 | 1.24e-01 | 7.60e-02 | 4.11e-02 | 1.66e-02 | 5.54e-03 | 1.70e-03 | 3.45e-04 | 6.67e-05 | 1.07e-05 | 1.38e-06 | 2.45e-07
SGT-EEC50 (5x40 BP it) | 1.20e-01 | 7.54e-02 | 4.05e-02 | 1.80e-02 | 4.62e-03 | 1.46e-03 | 2.47e-04 | 3.17e-05 | 4.70e-06 | 4.37e-07 | 1.30e-07
SGT-EEC50 (5x40 BP it) + OSD-2 | 1.24e-01 | 7.30e-02 | 3.72e-02 | 1.48e-02 | 4.61e-03 | 9.89e-04 | 2.24e-04 | 2.73e-05 | 5.22e-06 | 5.93e-07 | 0.00e+00
BP (50 it) | 1.24e-01 | 8.27e-02 | 4.72e-02 | 2.36e-02 | 7.27e-03 | 2.50e-03 | 4.58e-04 | 9.48e-05 | 1.10e-05 | 2.06e-06 | 1.51e-07

Inference profile at Eb/N0 = 3.0 dB (MACs / codeword: SGT-EEC50 (5x10 BP it) 4,527,164 per GNN call, SGT-EEC50 (5x40 BP it) 4,527,164 per GNN call; idle GPU power 32.6 W)

decoder [mode] | GPU lat. B=1 [ms] | GPU lat. large B [ms] | GPU throughput [cw/s] | avg GPU power [W] | energy/cw [uJ] | dyn. energy/cw [uJ] | CPU lat. B=1 [ms]
---|---|---|---|---|---|---|---
SGT-EEC50 (5x10 BP it) [fixed] | 37.957 | 624.22 (B=4096) | 6562 | 40.4 | 5819.70 | 1127.23 | 32.51
SGT-EEC50 (5x10 BP it) [fixed, CUDA graph] | 5.662 | 608.74 (B=4096) | 6729 | 41.6 | 5566.70 | 1200.73 | -
SGT-EEC50 (5x10 BP it) [early-stop] | 4.151 | 70.23 (B=4096) | 58319 | 49.5 | 2991.45 | 1019.92 | -
SGT-EEC50 (5x10 BP it) + OSD-2 [early-stop] | 3.673 | 147.39 (B=4096) | 27791 | 28.5 | 4076.70 | 0.00 | -
SGT-EEC50 (5x40 BP it) [fixed] | 118.074 | 883.57 (B=4096) | 4636 | 67.2 | 12956.05 | 6671.83 | 87.60
SGT-EEC50 (5x40 BP it) [fixed, CUDA graph] | 19.015 | 932.53 (B=4096) | 4392 | 48.1 | 9292.39 | 2995.85 | -
SGT-EEC50 (5x40 BP it) [early-stop] | 5.903 | 199.53 (B=4096) | 20528 | 30.2 | 5244.07 | 0.00 | -
SGT-EEC50 (5x40 BP it) + OSD-2 [early-stop] | 5.206 | 269.20 (B=4096) | 15216 | 67.4 | 17353.16 | 8963.08 | -
BP (50 it) [fixed] | 24.266 | 89.70 (B=4096) | 45662 | 66.6 | 1905.13 | 973.04 | 14.40
BP (50 it) [fixed, CUDA graph] | 3.279 | 90.10 (B=4096) | 45461 | 67.2 | 1098.79 | 566.02 | -
BP (50 it) [early-stop] | 4.353 | 54.50 (B=4096) | 75160 | 66.0 | 2991.40 | 1513.21 | -
