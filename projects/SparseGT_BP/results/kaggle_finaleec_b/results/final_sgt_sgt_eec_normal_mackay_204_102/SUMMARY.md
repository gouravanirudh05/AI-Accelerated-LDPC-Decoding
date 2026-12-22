# final_sgt_sgt_eec_normal_mackay_204_102

## final_sgt_sgt_eec_normal_mackay_204_102_mackay_204_102

GPU: Tesla T4

* SGT-EEC (5x10 BP it): 59713 parameters, trained 80.17 min on mackay_204_102
* SGT-EEC (5x40 BP it): 59713 parameters, trained 80.17 min on mackay_204_102

### GPU memory (measured on the training code)

decoder | train step peak [MB] (batch) | max train batch | inference peak [MB] (batch)
---|---|---|---
SGT-EEC (5x10 BP it) | 2118.8 (256) | 1024 | 2019.4 (4096)
SGT-EEC (5x40 BP it) | 2836.0 (256) | 1024 | 2019.4 (4096)

### mackay_204_102  (n=204, k=102, R=0.5, edges=612)

BLER | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB
---|---|---|---|---|---|---|---|---|---|
SGT-EEC (5x10 BP it) | 6.70e-01 | 4.09e-01 | 1.91e-01 | 5.05e-02 | 9.77e-03 | 1.27e-03 | 1.36e-04 | 1.63e-05 | 3.33e-06
SGT-EEC (5x10 BP it) + OSD-2 | 3.55e-01 | 1.83e-01 | 7.10e-02 | 1.60e-02 | 2.66e-03 | 2.39e-04 | 3.36e-05 | 2.66e-06 | 6.66e-07
SGT-EEC (5x40 BP it) | 5.83e-01 | 3.34e-01 | 1.38e-01 | 3.32e-02 | 6.96e-03 | 6.98e-04 | 8.53e-05 | 6.66e-06 | 3.00e-06
SGT-EEC (5x40 BP it) + OSD-2 | 3.79e-01 | 1.97e-01 | 7.62e-02 | 1.55e-02 | 2.64e-03 | 2.63e-04 | 3.16e-05 | 1.67e-06 | 9.99e-07
BP (50 it) | 6.38e-01 | 3.80e-01 | 1.75e-01 | 4.88e-02 | 1.22e-02 | 1.95e-03 | 3.76e-04 | 6.04e-05 | 6.99e-06

BER | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB
---|---|---|---|---|---|---|---|---|---|
SGT-EEC (5x10 BP it) | 6.94e-02 | 3.74e-02 | 1.57e-02 | 3.76e-03 | 7.14e-04 | 7.84e-05 | 7.13e-06 | 7.54e-07 | 9.80e-08
SGT-EEC (5x10 BP it) + OSD-2 | 6.14e-02 | 2.99e-02 | 1.10e-02 | 2.36e-03 | 3.76e-04 | 3.11e-05 | 3.65e-06 | 2.68e-07 | 6.53e-08
SGT-EEC (5x40 BP it) | 6.71e-02 | 3.48e-02 | 1.37e-02 | 3.05e-03 | 5.82e-04 | 5.35e-05 | 5.72e-06 | 3.76e-07 | 1.60e-07
SGT-EEC (5x40 BP it) + OSD-2 | 6.59e-02 | 3.21e-02 | 1.20e-02 | 2.40e-03 | 3.81e-04 | 3.46e-05 | 3.73e-06 | 1.83e-07 | 1.53e-07
BP (50 it) | 6.67e-02 | 3.57e-02 | 1.54e-02 | 3.97e-03 | 9.67e-04 | 1.36e-04 | 2.31e-05 | 2.56e-06 | 2.48e-07

Inference profile at Eb/N0 = 3.0 dB (MACs / codeword: SGT-EEC (5x10 BP it) 11,987,856 per GNN call, SGT-EEC (5x40 BP it) 11,987,856 per GNN call; idle GPU power 31.1 W)

decoder [mode] | GPU lat. B=1 [ms] | GPU lat. large B [ms] | GPU throughput [cw/s] | avg GPU power [W] | energy/cw [uJ] | dyn. energy/cw [uJ] | CPU lat. B=1 [ms]
---|---|---|---|---|---|---|---
SGT-EEC (5x10 BP it) [fixed] | 41.559 | 1069.06 (B=4096) | 3831 | 67.1 | 16708.69 | 8960.88 | 33.29
SGT-EEC (5x10 BP it) [fixed, CUDA graph] | 5.396 | 1092.14 (B=4096) | 3750 | 65.7 | 16897.31 | 8896.19 | -
SGT-EEC (5x10 BP it) [early-stop] | 3.035 | 82.09 (B=4096) | 49897 | 42.3 | 2935.70 | 776.44 | -
SGT-EEC (5x10 BP it) + OSD-2 [early-stop] | 165.375 | 214.71 (B=4096) | 19077 | 34.6 | 6516.45 | 664.32 | -
SGT-EEC (5x40 BP it) [fixed] | 125.143 | 1468.43 (B=4096) | 2789 | 67.2 | 22033.46 | 11835.50 | 87.12
SGT-EEC (5x40 BP it) [fixed, CUDA graph] | 19.163 | 1504.83 (B=4096) | 2722 | 66.1 | 22555.91 | 11934.92 | -
SGT-EEC (5x40 BP it) [early-stop] | 3.877 | 212.86 (B=4096) | 19243 | 34.1 | 6552.58 | 579.52 | -
SGT-EEC (5x40 BP it) + OSD-2 [early-stop] | 4.117 | 351.17 (B=4096) | 11664 | 33.4 | 12864.78 | 872.18 | -
BP (50 it) [fixed] | 38.399 | 119.90 (B=4096) | 34163 | 67.7 | 1975.86 | 1067.54 | 16.53
BP (50 it) [fixed, CUDA graph] | 3.313 | 120.72 (B=4096) | 33930 | 66.8 | 1519.54 | 811.89 | -
BP (50 it) [early-stop] | 4.279 | 58.92 (B=4096) | 69521 | 35.4 | 1788.88 | 216.87 | -
