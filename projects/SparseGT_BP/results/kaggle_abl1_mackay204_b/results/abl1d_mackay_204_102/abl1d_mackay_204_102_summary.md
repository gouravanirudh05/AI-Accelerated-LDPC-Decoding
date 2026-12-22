## abl1d_mackay_204_102

GPU: Tesla T4

* SGT ab_x_k100: 60417 parameters, trained 30.13 min on mackay_204_102
* SGT ab_x_k30: 60417 parameters, trained 30.04 min on mackay_204_102

### mackay_204_102  (n=204, k=102, R=0.5, edges=612)

BLER | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|
SGT ab_x_k100 | 1.76e-03 | 2.54e-04 | 2.43e-05
SGT ab_x_k30 | 2.59e-03 | 3.72e-04 | 5.37e-05
BP (50 it) | 2.12e-03 | 3.79e-04 | 5.94e-05

BER | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|
SGT ab_x_k100 | 1.13e-04 | 1.15e-05 | 9.47e-07
SGT ab_x_k30 | 1.45e-04 | 1.91e-05 | 2.52e-06
BP (50 it) | 1.70e-04 | 2.26e-05 | 2.50e-06

