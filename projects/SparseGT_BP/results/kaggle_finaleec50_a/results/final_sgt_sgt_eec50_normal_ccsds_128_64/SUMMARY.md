# final_sgt_sgt_eec50_normal_ccsds_128_64

## final_sgt_sgt_eec50_normal_ccsds_128_64_ccsds_128_64

GPU: Tesla T4

* SGT-EEC50 (5x10 BP it): 59841 parameters, trained 64.91 min on ccsds_128_64
* SGT-EEC50 (5x40 BP it): 59841 parameters, trained 64.91 min on ccsds_128_64

### GPU memory (measured on the training code)

decoder | train step peak [MB] (batch) | max train batch | inference peak [MB] (batch)
---|---|---|---
SGT-EEC50 (5x10 BP it) | 1146.3 (256) | 2048 | 1025.1 (4096)
SGT-EEC50 (5x40 BP it) | 1746.3 (256) | 2048 | 1025.1 (4096)

### ccsds_128_64  (n=128, k=64, R=0.5, edges=512)

BLER | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB | 5.5 dB | 6.0 dB
---|---|---|---|---|---|---|---|---|---|---|---|
SGT-EEC50 (5x10 BP it) | 8.17e-01 | 6.15e-01 | 3.86e-01 | 1.88e-01 | 7.54e-02 | 2.11e-02 | 4.52e-03 | 6.39e-04 | 8.48e-05 | 7.66e-06 | 3.33e-07
SGT-EEC50 (5x10 BP it) + OSD-2 | 3.18e-01 | 1.85e-01 | 8.62e-02 | 3.10e-02 | 1.25e-02 | 3.04e-03 | 5.81e-04 | 1.06e-04 | 9.33e-06 | 6.66e-07 | 0.00e+00
SGT-EEC50 (5x40 BP it) | 7.52e-01 | 5.41e-01 | 3.19e-01 | 1.38e-01 | 5.05e-02 | 1.31e-02 | 2.16e-03 | 2.49e-04 | 2.20e-05 | 1.33e-06 | 0.00e+00
SGT-EEC50 (5x40 BP it) + OSD-2 | 3.21e-01 | 1.89e-01 | 8.74e-02 | 2.91e-02 | 8.63e-03 | 2.24e-03 | 3.15e-04 | 3.81e-05 | 1.67e-06 | 3.33e-07 | 0.00e+00
BP (50 it) | 7.75e-01 | 5.65e-01 | 3.48e-01 | 1.56e-01 | 6.35e-02 | 1.65e-02 | 3.63e-03 | 5.25e-04 | 5.73e-05 | 5.00e-06 | 0.00e+00

BER | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB | 5.5 dB | 6.0 dB
---|---|---|---|---|---|---|---|---|---|---|---|
SGT-EEC50 (5x10 BP it) | 1.02e-01 | 7.15e-02 | 4.06e-02 | 1.87e-02 | 7.56e-03 | 2.01e-03 | 4.67e-04 | 6.08e-05 | 7.93e-06 | 7.86e-07 | 4.16e-08
SGT-EEC50 (5x10 BP it) + OSD-2 | 7.35e-02 | 4.23e-02 | 1.97e-02 | 6.97e-03 | 2.81e-03 | 6.83e-04 | 1.23e-04 | 2.38e-05 | 1.94e-06 | 1.72e-07 | 0.00e+00
SGT-EEC50 (5x40 BP it) | 9.80e-02 | 6.69e-02 | 3.63e-02 | 1.54e-02 | 5.48e-03 | 1.38e-03 | 2.33e-04 | 2.46e-05 | 2.24e-06 | 1.56e-07 | 0.00e+00
SGT-EEC50 (5x40 BP it) + OSD-2 | 7.42e-02 | 4.35e-02 | 1.98e-02 | 6.42e-03 | 1.92e-03 | 5.13e-04 | 6.99e-05 | 8.36e-06 | 3.59e-07 | 1.09e-07 | 0.00e+00
BP (50 it) | 9.90e-02 | 6.85e-02 | 3.90e-02 | 1.72e-02 | 7.00e-03 | 1.77e-03 | 3.47e-04 | 5.15e-05 | 5.62e-06 | 4.68e-07 | 0.00e+00

Inference profile at Eb/N0 = 4.0 dB (MACs / codeword: SGT-EEC50 (5x10 BP it) 3,844,096 per GNN call, SGT-EEC50 (5x40 BP it) 3,844,096 per GNN call; idle GPU power 34.6 W)

decoder [mode] | GPU lat. B=1 [ms] | GPU lat. large B [ms] | GPU throughput [cw/s] | avg GPU power [W] | energy/cw [uJ] | dyn. energy/cw [uJ] | CPU lat. B=1 [ms]
---|---|---|---|---|---|---|---
SGT-EEC50 (5x10 BP it) [fixed] | 34.309 | 589.28 (B=4096) | 6951 | 65.1 | 8672.13 | 4066.21 | 25.95
SGT-EEC50 (5x10 BP it) [fixed, CUDA graph] | 5.380 | 618.49 (B=4096) | 6623 | 64.8 | 8701.95 | 4061.37 | -
SGT-EEC50 (5x10 BP it) [early-stop] | 2.552 | 56.54 (B=4096) | 72444 | 36.2 | 1814.03 | 81.78 | -
SGT-EEC50 (5x10 BP it) + OSD-2 [early-stop] | 2.089 | 110.24 (B=4096) | 37156 | 34.4 | 3796.07 | 0.00 | -
SGT-EEC50 (5x40 BP it) [fixed] | 103.281 | 906.31 (B=4096) | 4519 | 65.2 | 12600.74 | 5913.61 | 67.32
SGT-EEC50 (5x40 BP it) [fixed, CUDA graph] | 18.728 | 945.53 (B=4096) | 4332 | 64.1 | 12552.01 | 5781.41 | -
SGT-EEC50 (5x40 BP it) [early-stop] | 3.160 | 157.12 (B=4096) | 26070 | 34.6 | 1637.66 | 1.37 | -
SGT-EEC50 (5x40 BP it) + OSD-2 [early-stop] | 2.791 | 215.82 (B=4096) | 18979 | 34.2 | 5604.33 | 0.00 | -
BP (50 it) [fixed] | 21.706 | 97.41 (B=4096) | 42048 | 67.1 | 1468.34 | 711.44 | 12.38
BP (50 it) [fixed, CUDA graph] | 3.192 | 97.68 (B=4096) | 41932 | 66.1 | 1177.97 | 561.65 | -
BP (50 it) [early-stop] | 2.868 | 44.40 (B=4096) | 92252 | 36.7 | 1302.06 | 75.63 | -
