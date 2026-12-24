# final_sgt_sgt_eec_normal_ccsds_128_64

## final_sgt_sgt_eec_normal_ccsds_128_64_ccsds_128_64

GPU: Tesla T4

* SGT-EEC (5x10 BP it): 59841 parameters, trained 80.05 min on ccsds_128_64
* SGT-EEC (5x40 BP it): 59841 parameters, trained 80.05 min on ccsds_128_64

### GPU memory (measured on the training code)

decoder | train step peak [MB] (batch) | max train batch | inference peak [MB] (batch)
---|---|---|---
SGT-EEC (5x10 BP it) | 1505.2 (256) | 2048 | 1358.1 (4096)
SGT-EEC (5x40 BP it) | 2105.2 (256) | 1024 | 1358.1 (4096)

### ccsds_128_64  (n=128, k=64, R=0.5, edges=512)

BLER | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB | 5.5 dB | 6.0 dB
---|---|---|---|---|---|---|---|---|---|---|---|
SGT-EEC (5x10 BP it) | 7.70e-01 | 5.68e-01 | 3.46e-01 | 1.55e-01 | 5.74e-02 | 1.64e-02 | 3.04e-03 | 2.87e-04 | 2.66e-05 | 1.33e-06 | 0.00e+00
SGT-EEC (5x10 BP it) + OSD-2 | 3.28e-01 | 1.87e-01 | 8.94e-02 | 3.32e-02 | 1.05e-02 | 2.49e-03 | 2.91e-04 | 5.87e-05 | 3.33e-06 | 0.00e+00 | -
SGT-EEC (5x40 BP it) | 7.25e-01 | 5.21e-01 | 3.09e-01 | 1.34e-01 | 4.76e-02 | 1.07e-02 | 1.78e-03 | 1.84e-04 | 1.13e-05 | 0.00e+00 | -
SGT-EEC (5x40 BP it) + OSD-2 | 3.33e-01 | 1.87e-01 | 8.84e-02 | 2.95e-02 | 9.68e-03 | 1.97e-03 | 2.44e-04 | 3.13e-05 | 9.99e-07 | 0.00e+00 | -
BP (50 it) | 7.75e-01 | 5.65e-01 | 3.48e-01 | 1.56e-01 | 6.37e-02 | 1.65e-02 | 3.59e-03 | 5.19e-04 | 5.57e-05 | 5.33e-06 | 0.00e+00

BER | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB | 4.5 dB | 5.0 dB | 5.5 dB | 6.0 dB
---|---|---|---|---|---|---|---|---|---|---|---|
SGT-EEC (5x10 BP it) | 1.01e-01 | 6.94e-02 | 3.84e-02 | 1.65e-02 | 5.91e-03 | 1.56e-03 | 2.86e-04 | 2.47e-05 | 2.24e-06 | 1.30e-07 | 0.00e+00
SGT-EEC (5x10 BP it) + OSD-2 | 7.74e-02 | 4.31e-02 | 2.00e-02 | 7.39e-03 | 2.27e-03 | 5.30e-04 | 6.03e-05 | 1.20e-05 | 7.55e-07 | 0.00e+00 | -
SGT-EEC (5x40 BP it) | 9.75e-02 | 6.65e-02 | 3.62e-02 | 1.51e-02 | 5.29e-03 | 1.12e-03 | 1.69e-04 | 1.71e-05 | 1.01e-06 | 0.00e+00 | -
SGT-EEC (5x40 BP it) + OSD-2 | 7.82e-02 | 4.29e-02 | 1.96e-02 | 6.66e-03 | 2.09e-03 | 4.14e-04 | 5.36e-05 | 6.59e-06 | 2.29e-07 | 0.00e+00 | -
BP (50 it) | 9.90e-02 | 6.85e-02 | 3.90e-02 | 1.71e-02 | 6.95e-03 | 1.77e-03 | 3.65e-04 | 5.49e-05 | 5.22e-06 | 5.72e-07 | 0.00e+00

Inference profile at Eb/N0 = 4.0 dB (MACs / codeword: SGT-EEC (5x10 BP it) 7,555,072 per GNN call, SGT-EEC (5x40 BP it) 7,555,072 per GNN call; idle GPU power 32.3 W)

decoder [mode] | GPU lat. B=1 [ms] | GPU lat. large B [ms] | GPU throughput [cw/s] | avg GPU power [W] | energy/cw [uJ] | dyn. energy/cw [uJ] | CPU lat. B=1 [ms]
---|---|---|---|---|---|---|---
SGT-EEC (5x10 BP it) [fixed] | 35.694 | 807.48 (B=4096) | 5073 | 65.2 | 12208.01 | 6160.14 | 24.29
SGT-EEC (5x10 BP it) [fixed, CUDA graph] | 5.154 | 817.41 (B=4096) | 5011 | 65.4 | 12047.82 | 6094.64 | -
SGT-EEC (5x10 BP it) [early-stop] | 2.620 | 59.24 (B=4096) | 69148 | 34.3 | 1819.12 | 105.23 | -
SGT-EEC (5x10 BP it) + OSD-2 [early-stop] | 2.153 | 122.87 (B=4096) | 33337 | 33.2 | 3583.94 | 96.98 | -
SGT-EEC (5x40 BP it) [fixed] | 106.811 | 1124.36 (B=4096) | 3643 | 64.3 | 16085.74 | 8003.51 | 63.54
SGT-EEC (5x40 BP it) [fixed, CUDA graph] | 18.660 | 1130.20 (B=4096) | 3624 | 65.7 | 16027.95 | 8147.19 | -
SGT-EEC (5x40 BP it) [early-stop] | 3.282 | 162.31 (B=4096) | 25236 | 32.0 | 3190.89 | 0.00 | -
SGT-EEC (5x40 BP it) + OSD-2 [early-stop] | 2.838 | 222.49 (B=4096) | 18410 | 32.3 | 6624.76 | 0.00 | -
BP (50 it) [fixed] | 22.539 | 97.37 (B=4096) | 42067 | 67.7 | 1511.01 | 790.10 | 13.50
BP (50 it) [fixed, CUDA graph] | 3.197 | 97.82 (B=4096) | 41873 | 66.3 | 1190.89 | 611.06 | -
BP (50 it) [early-stop] | 2.861 | 46.07 (B=4096) | 88903 | 35.5 | 1279.48 | 114.07 | -
