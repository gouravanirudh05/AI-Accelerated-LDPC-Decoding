## abl1c_mackay_204_102

GPU: Tesla T4

* SGT ab_x_sqrt: 60417 parameters, trained 30.13 min on mackay_204_102
* SGT ab_x_nogate: 52097 parameters, trained 30.04 min on mackay_204_102

### mackay_204_102  (n=204, k=102, R=0.5, edges=612)

BLER | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|
SGT ab_x_sqrt | 1.77e-03 | 2.39e-04 | 3.10e-05
SGT ab_x_nogate | 1.90e-03 | 3.19e-04 | 3.75e-05
BP (50 it) | 2.16e-03 | 3.83e-04 | 5.94e-05

BER | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|
SGT ab_x_sqrt | 1.07e-04 | 1.06e-05 | 1.39e-06
SGT ab_x_nogate | 1.06e-04 | 1.66e-05 | 1.67e-06
BP (50 it) | 1.69e-04 | 2.28e-05 | 2.60e-06

