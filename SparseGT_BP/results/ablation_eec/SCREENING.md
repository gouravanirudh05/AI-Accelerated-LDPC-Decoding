# EEC ablation, screening (30 min per run)

Score = mean BLER / BLER(BP(50)) on the same seeded frames at three high-SNR points; below 1 beats BP(50). Overall = geometric mean over the four codes, then over seeds. Repeats differ by 5-7 % on the mean and up to 26 % on one code.

arm | change | overall | seeds | 5G_BG2_k64_n128 | mackay_204_102 | wimax_576_288 | 5G_BG1_k528_n704
---|---|---|---|---|---|---|---|
ab_vn_k100 | EEC, bit tokens only, k=100% | 0.991 | 1 seed | 0.73 | 0.67 | 1.34 | 1.47
original | k x k attention + Tanner-graph bias, k=50% | 1.173 | 1.13 / 1.21 | 1.06 | 0.52 | 1.84 | 1.86
ab_x_k100 | EEC, EfficientMPT layer, k=100% | 1.235 | 1.20 / 1.27 | 0.94 | 0.71 | 1.73 | 2.00
ab_vn | EEC, bit tokens only, k=50% | 1.237 | 1.20 / 1.27 | 1.42 | 0.58 | 1.65 | 1.72
ab_x_sqrt | gate temperature sqrt(head dim) | 1.411 | 1 seed | 1.33 | 0.66 | 1.98 | 2.29
ab_x | EEC, EfficientMPT layer, k=50% | 1.449 | 1.41 / 1.49 | 1.50 | 0.73 | 1.90 | 2.10
ab_x_nogate | no global gate | 1.454 | 1 seed | 1.51 | 0.78 | 1.84 | 2.05
ab_x_L4 | 4 layers | 1.545 | 1 seed | 1.55 | 0.81 | 2.16 | 2.09
ab_x_lr | lr 5e-4 | 1.581 | 1 seed | 1.50 | 0.97 | 1.78 | 2.40
ab_x_k30 | EEC, EfficientMPT layer, k=30% | 1.979 | 1 seed | 2.35 | 1.03 | 2.81 | 2.24

## Cost: multiply-adds per stage (millions) / training steps in 30 min

arm | 5G_BG2_k64_n128 | mackay_204_102 | wimax_576_288 | 5G_BG1_k528_n704
---|---|---|---|---|
ab_vn_k100 | 8.9 / 8248 | 12.0 / 6382 | 33.9 / 2420 | 45.3 / 1945
original | 7.5 / 7900 | 11.5 / 5598 | 88.1 / 1154 | 134.0 / 985
ab_x_k100 | 14.0 / 6233 | 17.9 / 5028 | 50.6 / 1957 | 59.3 / 1759
ab_vn | 4.5 / 10980 | 6.1 / 8600 | 17.2 / 3053 | 23.0 / 2259
ab_x_sqrt | 9.6 / 8026 | 12.0 / 6126 | 33.9 / 2361 | 37.0 / 1950
ab_x | 9.6 / 8089 | 12.0 / 6509 | 33.9 / 2162 | 37.0 / 2035
ab_x_nogate | 9.6 / 8515 | 12.0 / 6533 | 33.9 / 2495 | 37.0 / 2010
ab_x_L4 | 19.1 / 4985 | 23.8 / 3900 | 67.4 / 2120 | 73.6 / 1453
ab_x_lr | 9.6 / 8088 | 12.0 / 6507 | 33.9 / 2165 | 37.0 / 2034
ab_x_k30 | 7.9 / 8400 | 9.7 / 6876 | 27.2 / 2560 | 28.2 / 2140
