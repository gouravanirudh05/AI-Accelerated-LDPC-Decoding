## abl1a_5G_BG2_k64_n128

GPU: Tesla T4

* SGT ab_orig_s1: 71169 parameters, trained 30.14 min on 5G_BG2_k64_n128
* SGT ab_vn: 62785 parameters, trained 30.04 min on 5G_BG2_k64_n128
* SGT ab_x_L4: 124353 parameters, trained 30.05 min on 5G_BG2_k64_n128

### 5G_BG2_k64_n128  (n=128, k=64, R=0.5, edges=463)

BLER | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|
SGT ab_orig_s1 | 3.36e-03 | 5.87e-04 | 7.49e-05
SGT ab_vn | 4.15e-03 | 7.18e-04 | 1.03e-04
SGT ab_x_L4 | 4.31e-03 | 7.63e-04 | 1.20e-04
BP (50 it) | 3.36e-03 | 4.98e-04 | 6.55e-05

BER | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|
SGT ab_orig_s1 | 5.22e-04 | 8.14e-05 | 1.31e-05
SGT ab_vn | 6.26e-04 | 1.09e-04 | 1.59e-05
SGT ab_x_L4 | 7.17e-04 | 1.23e-04 | 1.95e-05
BP (50 it) | 6.15e-04 | 8.26e-05 | 1.05e-05

