# final_sgt_sgt_eec_5g_5G_BG2_k256_n512

## final_sgt_sgt_eec_5g_5G_BG2_k256_n512_5G_BG2_k256_n512

GPU: Tesla T4

* SGT-EEC (5x10 BP it): 62785 parameters, trained 80.13 min on 5G_BG2_k256_n512
* SGT-EEC (5x40 BP it): 62785 parameters, trained 80.13 min on 5G_BG2_k256_n512

### GPU memory (measured on the training code)

decoder | train step peak [MB] (batch) | max train batch | inference peak [MB] (batch)
---|---|---|---
SGT-EEC (5x10 BP it) | 6187.9 (256) | 512 | 1927.3 (4096)
SGT-EEC (5x40 BP it) | 8400.4 (256) | 256 | 1927.3 (4096)

### 5G_BG2_k256_n512  (n=512, k=256, R=0.5, edges=1888)

BLER | 0.5 dB | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB
---|---|---|---|---|---|---|---|---|
SGT-EEC (5x10 BP it) | 7.43e-01 | 3.75e-01 | 9.77e-02 | 1.16e-02 | 7.08e-04 | 4.30e-05 | 1.00e-06 | 0.00e+00
SGT-EEC (5x10 BP it) + OSD-2 | 6.70e-01 | 3.22e-01 | 8.11e-02 | 9.77e-03 | 6.47e-04 | 3.10e-05 | 1.00e-06 | 0.00e+00
SGT-EEC (5x40 BP it) | 6.67e-01 | 3.09e-01 | 5.86e-02 | 5.35e-03 | 3.03e-04 | 1.60e-05 | 0.00e+00 | -
SGT-EEC (5x40 BP it) + OSD-2 | 6.26e-01 | 2.88e-01 | 5.42e-02 | 4.98e-03 | 2.68e-04 | 1.40e-05 | 0.00e+00 | -
BP (50 it) | 7.03e-01 | 3.38e-01 | 7.81e-02 | 8.97e-03 | 5.11e-04 | 3.40e-05 | 0.00e+00 | -

BER | 0.5 dB | 1.0 dB | 1.5 dB | 2.0 dB | 2.5 dB | 3.0 dB | 3.5 dB | 4.0 dB
---|---|---|---|---|---|---|---|---|
SGT-EEC (5x10 BP it) | 1.05e-01 | 4.85e-02 | 1.16e-02 | 1.23e-03 | 7.54e-05 | 4.17e-06 | 1.95e-08 | 0.00e+00
SGT-EEC (5x10 BP it) + OSD-2 | 1.32e-01 | 5.96e-02 | 1.37e-02 | 1.43e-03 | 1.01e-04 | 4.64e-06 | 1.95e-08 | 0.00e+00
SGT-EEC (5x40 BP it) | 9.91e-02 | 4.30e-02 | 7.61e-03 | 6.39e-04 | 3.44e-05 | 1.16e-06 | 0.00e+00 | -
SGT-EEC (5x40 BP it) + OSD-2 | 1.28e-01 | 5.56e-02 | 9.68e-03 | 8.22e-04 | 4.33e-05 | 1.39e-06 | 0.00e+00 | -
BP (50 it) | 1.01e-01 | 4.66e-02 | 9.34e-03 | 1.07e-03 | 5.75e-05 | 2.23e-06 | 0.00e+00 | -

Inference profile at Eb/N0 = 2.0 dB (MACs / codeword: SGT-EEC (5x10 BP it) 33,889,664 per GNN call, SGT-EEC (5x40 BP it) 33,889,664 per GNN call; idle GPU power 51.1 W)

decoder [mode] | GPU lat. B=1 [ms] | GPU lat. large B [ms] | GPU throughput [cw/s] | avg GPU power [W] | energy/cw [uJ] | dyn. energy/cw [uJ] | CPU lat. B=1 [ms]
---|---|---|---|---|---|---|---
SGT-EEC (5x10 BP it) [fixed] | 34.535 | 804.61 (B=1024) | 1273 | 64.0 | 51179.83 | 10314.84 | 42.29
SGT-EEC (5x10 BP it) [fixed, CUDA graph] | 6.432 | 839.52 (B=1024) | 1220 | 64.1 | 51602.91 | 10469.12 | -
SGT-EEC (5x10 BP it) [early-stop] | 5.718 | 101.65 (B=1024) | 10074 | 59.7 | 6019.09 | 870.90 | -
SGT-EEC (5x10 BP it) + OSD-2 [early-stop] | 4.693 | 362.13 (B=1024) | 2828 | 64.0 | 23370.95 | 4712.58 | -
SGT-EEC (5x40 BP it) [fixed] | 104.538 | 1088.80 (B=1024) | 940 | 31.9 | 34500.20 | 0.00 | 102.50
SGT-EEC (5x40 BP it) [fixed, CUDA graph] | 20.116 | 1140.15 (B=1024) | 898 | 65.0 | 70580.57 | 15107.81 | -
SGT-EEC (5x40 BP it) [early-stop] | 7.833 | 172.29 (B=1024) | 5943 | 64.4 | 11985.79 | 2476.33 | -
SGT-EEC (5x40 BP it) + OSD-2 [early-stop] | 5.508 | 415.11 (B=1024) | 2467 | 58.3 | 27143.11 | 3357.60 | -
BP (50 it) [fixed] | 21.889 | 90.89 (B=1024) | 11266 | 46.7 | 4148.94 | 0.00 | 15.61
BP (50 it) [fixed, CUDA graph] | 3.441 | 91.11 (B=1024) | 11240 | 40.9 | 3651.12 | 0.00 | -
BP (50 it) [early-stop] | 5.219 | 50.78 (B=1024) | 20163 | 36.5 | 1918.05 | 0.00 | -
