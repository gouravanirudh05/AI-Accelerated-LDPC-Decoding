## abl1b_5G_BG2_k64_n128

GPU: Tesla T4

* SGT ab_x: 65729 parameters, trained 30.14 min on 5G_BG2_k64_n128
* SGT ab_x_s1: 65729 parameters, trained 30.05 min on 5G_BG2_k64_n128
* SGT ab_x_lr: 65729 parameters, trained 30.04 min on 5G_BG2_k64_n128

### 5G_BG2_k64_n128  (n=128, k=64, R=0.5, edges=463)

BLER | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|
SGT ab_x | 4.52e-03 | 8.19e-04 | 1.10e-04
SGT ab_x_s1 | 4.72e-03 | 7.78e-04 | 9.77e-05
SGT ab_x_lr | 4.52e-03 | 7.95e-04 | 1.05e-04
BP (50 it) | 3.36e-03 | 4.98e-04 | 6.78e-05

BER | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|
SGT ab_x | 7.37e-04 | 1.22e-04 | 1.75e-05
SGT ab_x_s1 | 7.66e-04 | 1.23e-04 | 1.65e-05
SGT ab_x_lr | 7.53e-04 | 1.19e-04 | 1.76e-05
BP (50 it) | 6.24e-04 | 8.56e-05 | 1.12e-05

