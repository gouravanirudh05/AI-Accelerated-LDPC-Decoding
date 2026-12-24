# final_sgt_sgt_eec50_normal_mackay_408_204

## final_sgt_sgt_eec50_normal_mackay_408_204_mackay_408_204

GPU: Tesla T4

* SGT-EEC50 (5x10 BP it): 59713 parameters, trained 80.12 min on mackay_408_204
* SGT-EEC50 (5x40 BP it): 59713 parameters, trained 80.12 min on mackay_408_204

### GPU memory (measured on the training code)

decoder | train step peak [MB] (batch) | max train batch | inference peak [MB] (batch)
---|---|---|---
SGT-EEC50 (5x10 BP it) | 3119.9 (256) | 1024 | 1369.2 (4096)
SGT-EEC50 (5x40 BP it) | 4619.9 (256) | 512 | 1369.2 (4096)

### mackay_408_204  (n=408, k=204, R=0.5, edges=1224)

BLER | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|---|---|---|---|---|
SGT-EEC50 (5x10 BP it) | 7.40e-01 | 3.96e-01 | 1.27e-01 | 1.87e-02 | 1.42e-03 | 8.22e-05 | 5.00e-06 | 0.00e+00
SGT-EEC50 (5x10 BP it) + OSD-2 | 4.46e-01 | 1.65e-01 | 3.52e-02 | 3.26e-03 | 1.84e-04 | 5.00e-06 | 0.00e+00 | -
SGT-EEC50 (5x40 BP it) | 6.20e-01 | 2.75e-01 | 8.25e-02 | 9.77e-03 | 6.69e-04 | 3.35e-05 | 2.00e-06 | 5.00e-07
SGT-EEC50 (5x40 BP it) + OSD-2 | 4.74e-01 | 1.85e-01 | 4.08e-02 | 3.59e-03 | 2.10e-04 | 9.00e-06 | 1.00e-06 | 5.00e-07
BP (50 it) | 6.67e-01 | 3.20e-01 | 1.01e-01 | 1.64e-02 | 1.81e-03 | 1.56e-04 | 1.25e-05 | 5.00e-07

BER | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|---|---|---|---|---|
SGT-EEC50 (5x10 BP it) | 6.61e-02 | 2.92e-02 | 7.80e-03 | 9.04e-04 | 6.06e-05 | 2.37e-06 | 1.74e-07 | 0.00e+00
SGT-EEC50 (5x10 BP it) + OSD-2 | 6.96e-02 | 2.40e-02 | 4.78e-03 | 4.10e-04 | 2.33e-05 | 5.90e-07 | 0.00e+00 | -
SGT-EEC50 (5x40 BP it) | 6.26e-02 | 2.51e-02 | 6.73e-03 | 6.96e-04 | 3.90e-05 | 1.61e-06 | 6.12e-08 | 1.22e-08
SGT-EEC50 (5x40 BP it) + OSD-2 | 7.39e-02 | 2.73e-02 | 5.59e-03 | 4.63e-04 | 2.57e-05 | 1.27e-06 | 1.67e-07 | 5.39e-08
BP (50 it) | 6.15e-02 | 2.60e-02 | 7.41e-03 | 1.10e-03 | 9.60e-05 | 6.62e-06 | 5.44e-07 | 2.94e-08

Inference profile at Eb/N0 = 2.75 dB (MACs / codeword: SGT-EEC50 (5x10 BP it) 12,146,976 per GNN call, SGT-EEC50 (5x40 BP it) 12,146,976 per GNN call; idle GPU power 29.9 W)

decoder [mode] | GPU lat. B=1 [ms] | GPU lat. large B [ms] | GPU throughput [cw/s] | avg GPU power [W] | energy/cw [uJ] | dyn. energy/cw [uJ] | CPU lat. B=1 [ms]
---|---|---|---|---|---|---|---
SGT-EEC50 (5x10 BP it) [fixed] | 36.798 | 721.36 (B=2048) | 2839 | 67.1 | 23893.23 | 13253.12 | 32.08
SGT-EEC50 (5x10 BP it) [fixed, CUDA graph] | 5.960 | 751.98 (B=2048) | 2723 | 66.0 | 23920.35 | 13084.88 | -
SGT-EEC50 (5x10 BP it) [early-stop] | 16.549 | 69.69 (B=2048) | 29389 | 43.5 | 2677.50 | 835.41 | -
SGT-EEC50 (5x10 BP it) + OSD-2 [early-stop] | 3.009 | 282.05 (B=2048) | 7261 | 31.9 | 8925.78 | 566.09 | -
SGT-EEC50 (5x40 BP it) [fixed] | 114.649 | 1116.06 (B=2048) | 1835 | 65.5 | 36105.79 | 19637.03 | 82.07
SGT-EEC50 (5x40 BP it) [fixed, CUDA graph] | 19.373 | 1135.76 (B=2048) | 1803 | 65.4 | 36241.41 | 19667.71 | -
SGT-EEC50 (5x40 BP it) [early-stop] | 3.611 | 172.96 (B=2048) | 11841 | 34.3 | 5633.85 | 726.69 | -
SGT-EEC50 (5x40 BP it) + OSD-2 [early-stop] | 5.033 | 363.81 (B=2048) | 5629 | 32.3 | 11250.72 | 829.01 | -
BP (50 it) [fixed] | 22.998 | 118.80 (B=2048) | 17238 | 67.5 | 3971.98 | 2213.55 | 15.01
BP (50 it) [fixed, CUDA graph] | 3.331 | 119.20 (B=2048) | 17182 | 67.3 | 3959.32 | 2199.44 | -
BP (50 it) [early-stop] | 2.876 | 49.06 (B=2048) | 41747 | 45.2 | 1878.91 | 635.15 | -
