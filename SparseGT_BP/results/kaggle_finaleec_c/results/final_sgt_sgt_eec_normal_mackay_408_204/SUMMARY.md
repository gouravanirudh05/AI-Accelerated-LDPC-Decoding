# final_sgt_sgt_eec_normal_mackay_408_204

## final_sgt_sgt_eec_normal_mackay_408_204_mackay_408_204

GPU: Tesla T4

* SGT-EEC (5x10 BP it): 59713 parameters, trained 80.12 min on mackay_408_204
* SGT-EEC (5x40 BP it): 59713 parameters, trained 80.12 min on mackay_408_204

### GPU memory (measured on the training code)

decoder | train step peak [MB] (batch) | max train batch | inference peak [MB] (batch)
---|---|---|---
SGT-EEC (5x10 BP it) | 4294.7 (256) | 512 | 2057.6 (4096)
SGT-EEC (5x40 BP it) | 5794.7 (256) | 512 | 2057.6 (4096)

### mackay_408_204  (n=408, k=204, R=0.5, edges=1224)

BLER | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|---|---|---|---|---|
SGT-EEC (5x10 BP it) | 7.24e-01 | 3.75e-01 | 1.13e-01 | 1.79e-02 | 1.36e-03 | 6.98e-05 | 5.50e-06 | 0.00e+00
SGT-EEC (5x10 BP it) + OSD-2 | 4.56e-01 | 1.70e-01 | 3.76e-02 | 3.56e-03 | 2.19e-04 | 6.00e-06 | 1.00e-06 | 5.00e-07
SGT-EEC (5x40 BP it) | 6.16e-01 | 2.74e-01 | 7.67e-02 | 9.86e-03 | 7.25e-04 | 3.45e-05 | 2.00e-06 | 0.00e+00
SGT-EEC (5x40 BP it) + OSD-2 | 4.90e-01 | 1.92e-01 | 3.98e-02 | 4.07e-03 | 2.10e-04 | 6.50e-06 | 5.00e-07 | 0.00e+00
BP (50 it) | 6.67e-01 | 3.20e-01 | 1.01e-01 | 1.64e-02 | 1.81e-03 | 1.54e-04 | 1.30e-05 | 5.00e-07

BER | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|---|---|---|---|---|
SGT-EEC (5x10 BP it) | 6.64e-02 | 2.84e-02 | 7.51e-03 | 9.12e-04 | 6.21e-05 | 2.22e-06 | 1.59e-07 | 0.00e+00
SGT-EEC (5x10 BP it) + OSD-2 | 7.06e-02 | 2.49e-02 | 5.11e-03 | 4.54e-04 | 2.64e-05 | 6.64e-07 | 8.57e-08 | 4.90e-08
SGT-EEC (5x40 BP it) | 6.46e-02 | 2.59e-02 | 6.48e-03 | 7.09e-04 | 4.50e-05 | 1.33e-06 | 5.39e-08 | 0.00e+00
SGT-EEC (5x40 BP it) + OSD-2 | 7.63e-02 | 2.82e-02 | 5.47e-03 | 5.30e-04 | 2.56e-05 | 8.40e-07 | 3.43e-08 | 0.00e+00
BP (50 it) | 6.15e-02 | 2.60e-02 | 7.41e-03 | 1.10e-03 | 9.51e-05 | 6.64e-06 | 5.41e-07 | 4.90e-08

Inference profile at Eb/N0 = 2.75 dB (MACs / codeword: SGT-EEC (5x10 BP it) 23,975,712 per GNN call, SGT-EEC (5x40 BP it) 23,975,712 per GNN call; idle GPU power 32.1 W)

decoder [mode] | GPU lat. B=1 [ms] | GPU lat. large B [ms] | GPU throughput [cw/s] | avg GPU power [W] | energy/cw [uJ] | dyn. energy/cw [uJ] | CPU lat. B=1 [ms]
---|---|---|---|---|---|---|---
SGT-EEC (5x10 BP it) [fixed] | 35.200 | 1095.64 (B=2048) | 1869 | 65.3 | 34576.66 | 17605.39 | 33.15
SGT-EEC (5x10 BP it) [fixed, CUDA graph] | 6.018 | 1093.20 (B=2048) | 1873 | 64.8 | 35077.88 | 17727.11 | -
SGT-EEC (5x10 BP it) [early-stop] | 15.322 | 67.02 (B=2048) | 30556 | 54.0 | 3092.73 | 1256.25 | -
SGT-EEC (5x10 BP it) + OSD-2 [early-stop] | 2.746 | 265.33 (B=2048) | 7719 | 37.3 | 9811.06 | 1379.21 | -
SGT-EEC (5x40 BP it) [fixed] | 176.262 | 1538.24 (B=2048) | 1331 | 64.7 | 48105.05 | 24288.17 | 76.24
SGT-EEC (5x40 BP it) [fixed, CUDA graph] | 19.398 | 1485.19 (B=2048) | 1379 | 65.7 | 47989.38 | 24583.34 | -
SGT-EEC (5x40 BP it) [early-stop] | 3.339 | 163.41 (B=2048) | 12533 | 36.4 | 5675.38 | 677.16 | -
SGT-EEC (5x40 BP it) + OSD-2 [early-stop] | 4.628 | 348.92 (B=2048) | 5870 | 33.9 | 10916.14 | 598.74 | -
BP (50 it) [fixed] | 21.839 | 120.55 (B=2048) | 16988 | 66.0 | 3959.91 | 2037.12 | 15.51
BP (50 it) [fixed, CUDA graph] | 3.332 | 121.59 (B=2048) | 16843 | 66.4 | 4017.07 | 2077.21 | -
BP (50 it) [early-stop] | 2.830 | 47.89 (B=2048) | 42761 | 49.3 | 2019.00 | 705.87 | -
