# final_sgt_sgt_eec_normal_mackay_96_48

## final_sgt_sgt_eec_normal_mackay_96_48_mackay_96_48

GPU: Tesla T4

* SGT-EEC (5x10 BP it): 59713 parameters, trained 80.12 min on mackay_96_48
* SGT-EEC (5x40 BP it): 59713 parameters, trained 80.12 min on mackay_96_48

### GPU memory (measured on the training code)

decoder | train step peak [MB] (batch) | max train batch | inference peak [MB] (batch)
---|---|---|---
SGT-EEC (5x10 BP it) | 993.5 (256) | 2048 | 1014.9 (4096)
SGT-EEC (5x40 BP it) | 1331.0 (256) | 2048 | 1014.9 (4096)

### mackay_96_48  (n=96, k=48, R=0.5, edges=288)

BLER | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB | 5.5 dB | 6.0 dB | 6.5 dB
---|---|---|---|---|---|---|---|---|---|---|---|---|
SGT-EEC (5x10 BP it) | 5.59e-01 | 3.71e-01 | 1.96e-01 | 8.64e-02 | 3.08e-02 | 8.79e-03 | 2.08e-03 | 3.04e-04 | 4.67e-05 | 8.99e-06 | 2.66e-06 | 6.66e-07
SGT-EEC (5x10 BP it) + OSD-2 | 3.07e-01 | 1.79e-01 | 8.54e-02 | 3.42e-02 | 1.02e-02 | 2.79e-03 | 6.49e-04 | 1.00e-04 | 2.33e-05 | 6.99e-06 | 2.00e-06 | 6.66e-07
SGT-EEC (5x40 BP it) | 5.26e-01 | 3.37e-01 | 1.77e-01 | 7.45e-02 | 2.56e-02 | 6.90e-03 | 1.46e-03 | 2.52e-04 | 3.37e-05 | 8.33e-06 | 1.67e-06 | 6.66e-07
SGT-EEC (5x40 BP it) + OSD-2 | 3.14e-01 | 1.72e-01 | 8.11e-02 | 3.37e-02 | 1.01e-02 | 2.74e-03 | 6.42e-04 | 1.03e-04 | 2.10e-05 | 6.99e-06 | 2.00e-06 | 6.66e-07
BP (50 it) | 5.84e-01 | 3.85e-01 | 2.12e-01 | 9.86e-02 | 3.64e-02 | 1.28e-02 | 3.30e-03 | 7.05e-04 | 1.48e-04 | 2.66e-05 | 6.99e-06 | 1.67e-06

BER | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB | 5.5 dB | 6.0 dB | 6.5 dB
---|---|---|---|---|---|---|---|---|---|---|---|---|
SGT-EEC (5x10 BP it) | 7.06e-02 | 4.31e-02 | 2.18e-02 | 9.42e-03 | 3.25e-03 | 8.44e-04 | 1.77e-04 | 2.45e-05 | 3.33e-06 | 6.11e-07 | 1.87e-07 | 4.86e-08
SGT-EEC (5x10 BP it) + OSD-2 | 6.01e-02 | 3.40e-02 | 1.55e-02 | 6.28e-03 | 1.80e-03 | 4.24e-04 | 9.18e-05 | 1.15e-05 | 2.21e-06 | 5.41e-07 | 1.53e-07 | 5.55e-08
SGT-EEC (5x40 BP it) | 6.92e-02 | 4.12e-02 | 2.04e-02 | 8.40e-03 | 2.83e-03 | 7.22e-04 | 1.37e-04 | 2.14e-05 | 2.62e-06 | 5.83e-07 | 1.18e-07 | 5.55e-08
SGT-EEC (5x40 BP it) + OSD-2 | 6.17e-02 | 3.30e-02 | 1.48e-02 | 6.14e-03 | 1.81e-03 | 4.06e-04 | 9.20e-05 | 1.17e-05 | 1.85e-06 | 5.20e-07 | 1.53e-07 | 5.55e-08
BP (50 it) | 7.06e-02 | 4.43e-02 | 2.31e-02 | 1.07e-02 | 3.80e-03 | 1.23e-03 | 3.15e-04 | 6.31e-05 | 1.14e-05 | 1.93e-06 | 5.13e-07 | 1.04e-07

Inference profile at Eb/N0 = 4.0 dB (MACs / codeword: SGT-EEC (5x10 BP it) 5,641,344 per GNN call, SGT-EEC (5x40 BP it) 5,641,344 per GNN call; idle GPU power 28.7 W)

decoder [mode] | GPU lat. B=1 [ms] | GPU lat. large B [ms] | GPU throughput [cw/s] | avg GPU power [W] | energy/cw [uJ] | dyn. energy/cw [uJ] | CPU lat. B=1 [ms]
---|---|---|---|---|---|---|---
SGT-EEC (5x10 BP it) [fixed] | 38.072 | 487.01 (B=4096) | 8410 | 68.4 | 7743.36 | 4487.29 | 39.69
SGT-EEC (5x10 BP it) [fixed, CUDA graph] | 4.745 | 491.14 (B=4096) | 8340 | 67.4 | 7716.66 | 4423.29 | -
SGT-EEC (5x10 BP it) [early-stop] | 2.115 | 59.73 (B=4096) | 68572 | 30.8 | 1801.78 | 118.54 | -
SGT-EEC (5x10 BP it) + OSD-2 [early-stop] | 2.224 | 110.33 (B=4096) | 37125 | 30.7 | 3374.35 | 212.64 | -
SGT-EEC (5x40 BP it) [fixed] | 112.682 | 672.85 (B=4096) | 6088 | 65.9 | 10066.10 | 5678.41 | 72.24
SGT-EEC (5x40 BP it) [fixed, CUDA graph] | 17.363 | 682.53 (B=4096) | 6001 | 65.7 | 9860.64 | 5547.06 | -
SGT-EEC (5x40 BP it) [early-stop] | 1.259 | 164.54 (B=4096) | 24893 | 31.3 | 1156.19 | 93.95 | -
SGT-EEC (5x40 BP it) + OSD-2 [early-stop] | 2.182 | 206.62 (B=4096) | 19824 | 30.4 | 6267.78 | 349.67 | -
BP (50 it) [fixed] | 22.173 | 55.32 (B=4096) | 74037 | 51.1 | 1222.08 | 535.26 | 13.10
BP (50 it) [fixed, CUDA graph] | 3.628 | 55.00 (B=4096) | 74468 | 68.0 | 636.76 | 367.68 | -
BP (50 it) [early-stop] | 0.960 | 42.49 (B=4096) | 96393 | 31.2 | 1271.47 | 98.68 | -
