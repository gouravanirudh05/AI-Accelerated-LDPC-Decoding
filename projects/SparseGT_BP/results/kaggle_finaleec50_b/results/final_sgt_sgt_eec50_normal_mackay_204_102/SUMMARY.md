# final_sgt_sgt_eec50_normal_mackay_204_102

## final_sgt_sgt_eec50_normal_mackay_204_102_mackay_204_102

GPU: Tesla T4

* SGT-EEC50 (5x10 BP it): 59713 parameters, trained 80.12 min on mackay_204_102
* SGT-EEC50 (5x40 BP it): 59713 parameters, trained 80.12 min on mackay_204_102

### GPU memory (measured on the training code)

decoder | train step peak [MB] (batch) | max train batch | inference peak [MB] (batch)
---|---|---|---
SGT-EEC50 (5x10 BP it) | 1553.5 (256) | 2048 | 1330.7 (4096)
SGT-EEC50 (5x40 BP it) | 2270.7 (256) | 1024 | 1330.7 (4096)

### mackay_204_102  (n=204, k=102, R=0.5, edges=612)

BLER | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB
---|---|---|---|---|---|---|---|---|---|
SGT-EEC50 (5x10 BP it) | 6.57e-01 | 3.95e-01 | 1.82e-01 | 4.88e-02 | 1.02e-02 | 1.34e-03 | 1.52e-04 | 1.53e-05 | 3.00e-06
SGT-EEC50 (5x10 BP it) + OSD-2 | 3.57e-01 | 1.80e-01 | 6.86e-02 | 1.44e-02 | 2.26e-03 | 2.16e-04 | 3.20e-05 | 3.33e-06 | 3.33e-07
SGT-EEC50 (5x40 BP it) | 5.76e-01 | 3.30e-01 | 1.39e-01 | 3.44e-02 | 6.53e-03 | 7.86e-04 | 8.17e-05 | 8.66e-06 | 1.33e-06
SGT-EEC50 (5x40 BP it) + OSD-2 | 3.83e-01 | 1.88e-01 | 7.01e-02 | 1.35e-02 | 2.35e-03 | 2.26e-04 | 2.83e-05 | 3.33e-06 | 6.66e-07
BP (50 it) | 6.38e-01 | 3.80e-01 | 1.75e-01 | 4.88e-02 | 1.22e-02 | 1.95e-03 | 3.76e-04 | 5.98e-05 | 6.99e-06

BER | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB
---|---|---|---|---|---|---|---|---|---|
SGT-EEC50 (5x10 BP it) | 6.96e-02 | 3.74e-02 | 1.57e-02 | 3.74e-03 | 7.51e-04 | 6.88e-05 | 8.36e-06 | 6.86e-07 | 1.04e-07
SGT-EEC50 (5x10 BP it) + OSD-2 | 6.26e-02 | 2.97e-02 | 1.09e-02 | 2.21e-03 | 3.10e-04 | 2.85e-05 | 3.55e-06 | 3.56e-07 | 3.59e-08
SGT-EEC50 (5x40 BP it) | 6.67e-02 | 3.48e-02 | 1.36e-02 | 3.08e-03 | 5.45e-04 | 5.43e-05 | 4.86e-06 | 4.31e-07 | 7.18e-08
SGT-EEC50 (5x40 BP it) + OSD-2 | 6.70e-02 | 3.09e-02 | 1.12e-02 | 2.15e-03 | 3.40e-04 | 3.07e-05 | 3.10e-06 | 4.18e-07 | 4.25e-08
BP (50 it) | 6.67e-02 | 3.57e-02 | 1.54e-02 | 3.98e-03 | 9.75e-04 | 1.37e-04 | 2.38e-05 | 2.50e-06 | 2.71e-07

Inference profile at Eb/N0 = 3.0 dB (MACs / codeword: SGT-EEC50 (5x10 BP it) 6,073,488 per GNN call, SGT-EEC50 (5x40 BP it) 6,073,488 per GNN call; idle GPU power 28.6 W)

decoder [mode] | GPU lat. B=1 [ms] | GPU lat. large B [ms] | GPU throughput [cw/s] | avg GPU power [W] | energy/cw [uJ] | dyn. energy/cw [uJ] | CPU lat. B=1 [ms]
---|---|---|---|---|---|---|---
SGT-EEC50 (5x10 BP it) [fixed] | 37.240 | 716.11 (B=4096) | 5720 | 68.1 | 11391.86 | 6601.70 | 34.27
SGT-EEC50 (5x10 BP it) [fixed, CUDA graph] | 5.206 | 741.92 (B=4096) | 5521 | 67.7 | 11619.17 | 6701.89 | -
SGT-EEC50 (5x10 BP it) [early-stop] | 2.792 | 73.43 (B=4096) | 55781 | 37.4 | 2397.38 | 561.59 | -
SGT-EEC50 (5x10 BP it) + OSD-2 [early-stop] | 27.025 | 179.70 (B=4096) | 22793 | 30.8 | 5330.41 | 376.60 | -
SGT-EEC50 (5x40 BP it) [fixed] | 118.668 | 1102.66 (B=4096) | 3715 | 66.4 | 16138.21 | 9182.86 | 88.83
SGT-EEC50 (5x40 BP it) [fixed, CUDA graph] | 18.981 | 1141.09 (B=4096) | 3590 | 65.7 | 16654.25 | 9399.78 | -
SGT-EEC50 (5x40 BP it) [early-stop] | 6.897 | 193.57 (B=4096) | 21161 | 32.4 | 5748.19 | 664.55 | -
SGT-EEC50 (5x40 BP it) + OSD-2 [early-stop] | 3.719 | 295.96 (B=4096) | 13840 | 32.0 | 8864.26 | 934.35 | -
BP (50 it) [fixed] | 23.916 | 117.25 (B=4096) | 34934 | 67.6 | 1727.85 | 995.77 | 15.80
BP (50 it) [fixed, CUDA graph] | 3.274 | 116.60 (B=4096) | 35129 | 68.6 | 1473.24 | 858.35 | -
BP (50 it) [early-stop] | 3.764 | 53.48 (B=4096) | 76583 | 32.0 | 1479.75 | 156.34 | -
