## abl1c_5G_BG2_k64_n128

GPU: Tesla T4

* SGT ab_x_sqrt: 65729 parameters, trained 30.15 min on 5G_BG2_k64_n128
* SGT ab_x_nogate: 57409 parameters, trained 30.04 min on 5G_BG2_k64_n128

### 5G_BG2_k64_n128  (n=128, k=64, R=0.5, edges=463)

BLER | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|
SGT ab_x_sqrt | 4.07e-03 | 6.85e-04 | 9.39e-05
SGT ab_x_nogate | 4.48e-03 | 8.03e-04 | 1.06e-04
BP (50 it) | 3.36e-03 | 4.98e-04 | 6.66e-05

BER | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|
SGT ab_x_sqrt | 6.88e-04 | 1.14e-04 | 1.58e-05
SGT ab_x_nogate | 7.09e-04 | 1.08e-04 | 1.74e-05
BP (50 it) | 6.14e-04 | 8.37e-05 | 1.09e-05

