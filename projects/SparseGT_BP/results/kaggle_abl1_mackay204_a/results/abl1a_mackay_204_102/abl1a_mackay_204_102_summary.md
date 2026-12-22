## abl1a_mackay_204_102

GPU: Tesla T4

* SGT ab_orig_s1: 68097 parameters, trained 30.12 min on mackay_204_102
* SGT ab_vn: 59713 parameters, trained 30.03 min on mackay_204_102
* SGT ab_x_L4: 119041 parameters, trained 30.05 min on mackay_204_102

### mackay_204_102  (n=204, k=102, R=0.5, edges=612)

BLER | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|
SGT ab_orig_s1 | 1.63e-03 | 1.84e-04 | 2.07e-05
SGT ab_vn | 1.59e-03 | 1.91e-04 | 2.16e-05
SGT ab_x_L4 | 1.90e-03 | 3.33e-04 | 4.20e-05
BP (50 it) | 2.16e-03 | 3.83e-04 | 6.03e-05

BER | 3.5 dB | 4.0 dB | 4.5 dB
---|---|---|---|
SGT ab_orig_s1 | 1.04e-04 | 8.28e-06 | 8.91e-07
SGT ab_vn | 9.51e-05 | 9.85e-06 | 1.06e-06
SGT ab_x_L4 | 1.13e-04 | 1.78e-05 | 1.85e-06
BP (50 it) | 1.72e-04 | 2.34e-05 | 2.61e-06

