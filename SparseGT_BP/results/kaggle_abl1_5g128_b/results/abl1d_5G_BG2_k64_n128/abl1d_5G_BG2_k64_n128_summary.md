## abl1d_5G_BG2_k64_n128

GPU: Tesla T4

* SGT ab_x_k100: 65729 parameters, trained 30.15 min on 5G_BG2_k64_n128
* SGT ab_x_k30: 65729 parameters, trained 30.06 min on 5G_BG2_k64_n128

### 5G_BG2_k64_n128  (n=128, k=64, R=0.5, edges=463)

BLER | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|
SGT ab_x_k100 | 3.23e-03 | 4.49e-04 | 6.29e-05
SGT ab_x_k30 | 5.27e-03 | 1.19e-03 | 2.07e-04
BP (50 it) | 3.36e-03 | 4.98e-04 | 6.65e-05

BER | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|
SGT ab_x_k100 | 4.65e-04 | 6.26e-05 | 8.78e-06
SGT ab_x_k30 | 9.34e-04 | 1.86e-04 | 3.17e-05
BP (50 it) | 6.22e-04 | 8.41e-05 | 1.10e-05

