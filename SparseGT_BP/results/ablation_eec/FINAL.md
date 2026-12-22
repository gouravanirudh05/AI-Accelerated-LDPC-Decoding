# EEC ablation: final comparison

80 min training per code, deep Monte Carlo, same frames. Ratio < 1 means the first decoder has fewer frame errors. Mean = geometric mean over the 10 codes; CI = 95 % t interval over codes, for these 10 codes and one training run each. 'Better' counts operating points (20 in total).

comparison | budget | mean ratio | 95 % CI | better at
---|---|---|---|---
SGT-EEC vs SGT | 5x10 | 0.865 | 0.72 - 1.04 | 16 / 20
SGT-EEC vs SGT | 5x40 | 1.014 | 0.92 - 1.12 | 9 / 20
SGT-EEC vs SGT | 5x10+OSD-2 | 0.810 | 0.68 - 0.97 | 17 / 19
SGT-EEC vs SGT | 5x40+OSD-2 | 0.835 | 0.70 - 1.00 | 12 / 19
SGT-EEC vs BP-GNN | 5x10 | 0.957 | 0.76 - 1.21 | 9 / 20
SGT-EEC vs BP-GNN | 5x40 | 0.980 | 0.87 - 1.10 | 11 / 19
SGT-EEC vs BP-GNN | 5x10+OSD-2 | 0.847 | 0.69 - 1.04 | 14 / 19
SGT-EEC vs BP-GNN | 5x40+OSD-2 | 0.808 | 0.61 - 1.07 | 11 / 19
SGT-EEC50 vs SGT | 5x10 | 1.065 | 0.84 - 1.36 | 8 / 20
SGT-EEC50 vs SGT | 5x40 | 1.064 | 0.92 - 1.23 | 7 / 20
SGT-EEC50 vs SGT | 5x10+OSD-2 | 1.079 | 0.79 - 1.47 | 6 / 19
SGT-EEC50 vs SGT | 5x40+OSD-2 | 1.020 | 0.91 - 1.15 | 9 / 19
SGT-EEC50 vs BP-GNN | 5x10 | 1.179 | 1.06 - 1.32 | 3 / 20
SGT-EEC50 vs BP-GNN | 5x40 | 1.085 | 0.98 - 1.20 | 5 / 19
SGT-EEC50 vs BP-GNN | 5x10+OSD-2 | 1.128 | 0.99 - 1.28 | 4 / 19
SGT-EEC50 vs BP-GNN | 5x40+OSD-2 | 0.987 | 0.82 - 1.20 | 8 / 19
SGT-EEC 5x10 vs BP(50) | - | 0.846 | 0.51 - 1.40 | 12 / 20
SGT-EEC 5x40 vs BP(200) | - | 0.766 | 0.56 - 1.04 | 15 / 20
SGT-EEC50 5x10 vs BP(50) | - | 1.042 | 0.65 - 1.66 | 5 / 20
SGT-EEC50 5x40 vs BP(200) | - | 0.804 | 0.55 - 1.17 | 12 / 20
SGT 5x10 vs BP(50) | - | 0.978 | 0.56 - 1.70 | 7 / 20
SGT 5x40 vs BP(200) | - | 0.756 | 0.53 - 1.07 | 14 / 20

## Ratio to the original SGT, per code (mean of the two operating points)

code | SGT-EEC 5x10 | SGT-EEC 5x40 | SGT-EEC50 5x10 | SGT-EEC50 5x40
---|---|---|---|---
mackay_96_48 | 0.91 | 1.06 | 1.03 | 1.15
5G_BG2_k64_n128 | 0.57 | 0.73 | 1.12 | 1.04
ccsds_128_64 | 0.89 | 1.11 | 2.36 | 1.80
mackay_204_102 | 1.38 | 1.20 | 1.26 | 0.91
5G_BG2_k128_n256 | 0.77 | 1.16 | 1.13 | 1.12
mackay_408_204 | 0.85 | 1.00 | 0.94 | 0.95
5G_BG2_k256_n512 | 0.77 | 1.01 | 0.87 | 0.88
wimax_576_288 | 0.65 | 0.93 | 0.66 | 1.09
5G_BG1_k528_n704 | 0.95 | 1.03 | 0.81 | 0.93
5G_BG1_k1056_n1408 | 1.19 | 0.99 | 1.10 | 1.00

## Training and size

code | steps SGT | steps SGT-EEC | steps SGT-EEC50 | train batch | MACs/stage SGT | SGT-EEC | SGT-EEC50 | BP-GNN
---|---|---|---|---|---|---|---|---
mackay_96_48 | 34500 | 35834 | 41899 | 384 | 4.0 M | 5.6 M | 2.9 M | 2.6 M
5G_BG2_k64_n128 | 21750 | 20650 | 28772 | 384 | 7.5 M | 8.9 M | 4.5 M | 4.2 M
ccsds_128_64 | 27496 | 24589 | 25500 | 384 | 5.8 M | 7.6 M | 3.8 M | 4.0 M
mackay_204_102 | 14548 | 17540 | 24022 | 384 | 11.5 M | 12.0 M | 6.1 M | 5.5 M
5G_BG2_k128_n256 | 7910 | 10196 | 14410 | 384 | 24.1 M | 17.9 M | 9.1 M | 8.5 M
mackay_408_204 | 4707 | 8474 | 11406 | 384 | 41.1 M | 24.0 M | 12.1 M | 11.0 M
5G_BG2_k256_n512 | 3333 | 6741 | 8239 | 288 | 93.4 M | 33.9 M | 17.2 M | 16.5 M
wimax_576_288 | 3282 | 6786 | 8300 | 320 | 88.1 M | 33.9 M | 17.2 M | 16.0 M
5G_BG1_k528_n704 | 2731 | 5740 | 6330 | 192 | 134.0 M | 45.3 M | 23.0 M | 22.5 M
5G_BG1_k1056_n1408 | 2606 | 4198 | 4470 | 32 | 768.1 M | 90.6 M | 46.1 M | 45.0 M

## Cost relative to BP(50) of the same profiling session (early stop, Tesla T4)

Large-batch throughput (< 1 = slower than BP(50)) and energy per codeword (> 1 = more energy than BP(50)). Mean = geometric mean over the codes.

Throughput, 5x10:

code | BP-GNN | SGT | SGT-EEC | SGT-EEC50
---|---|---|---|---|
mackay_96_48 | 0.67 | 0.71 | 0.70 | 0.73
5G_BG2_k64_n128 | 0.68 | 0.71 | 0.71 | 0.76
ccsds_128_64 | 0.70 | 0.73 | 0.81 | 0.78
mackay_204_102 | 0.61 | 0.66 | 0.69 | 0.73
5G_BG2_k128_n256 | 0.55 | 0.52 | 0.66 | 0.69
mackay_408_204 | 0.64 | 0.66 | 0.73 | 0.75
5G_BG2_k256_n512 | 0.33 | 0.29 | 0.50 | 0.57
wimax_576_288 | 0.64 | 0.59 | 0.64 | 0.71
5G_BG1_k528_n704 | 0.53 | 0.60 | 0.69 | 0.75
5G_BG1_k1056_n1408 | 0.50 | 0.21 | 0.41 | 0.43
mean | 0.57 | 0.53 | 0.64 | 0.68

Throughput, 5x40:

code | BP-GNN | SGT | SGT-EEC | SGT-EEC50
---|---|---|---|---|
mackay_96_48 | 0.26 | 0.27 | 0.26 | 0.26
5G_BG2_k64_n128 | 0.28 | 0.30 | 0.29 | 0.29
ccsds_128_64 | 0.27 | 0.28 | 0.30 | 0.28
mackay_204_102 | 0.27 | 0.29 | 0.29 | 0.29
5G_BG2_k128_n256 | 0.32 | 0.30 | 0.30 | 0.29
mackay_408_204 | 0.34 | 0.28 | 0.29 | 0.30
5G_BG2_k256_n512 | 0.41 | 0.29 | 0.31 | 0.30
wimax_576_288 | 0.39 | 0.27 | 0.26 | 0.27
5G_BG1_k528_n704 | 0.29 | 0.30 | 0.31 | 0.32
5G_BG1_k1056_n1408 | 0.76 | 0.89 | 0.89 | 0.90
mean | 0.34 | 0.32 | 0.32 | 0.32

Energy, 5x10:

code | BP-GNN | SGT | SGT-EEC | SGT-EEC50
---|---|---|---|---|
mackay_96_48 | 1.63 | 1.31 | 1.38 | 1.24
5G_BG2_k64_n128 | 1.64 | 1.67 | 1.57 | 1.59
ccsds_128_64 | 1.54 | 1.42 | 1.40 | 1.41
mackay_204_102 | 1.77 | 1.57 | 1.66 | 1.56
5G_BG2_k128_n256 | 2.13 | 2.18 | 2.03 | 1.78
mackay_408_204 | 1.63 | 1.77 | 1.43 | 1.32
5G_BG2_k256_n512 | 2.25 | 3.70 | 2.10 | 1.77
wimax_576_288 | 1.07 | 1.88 | 1.42 | 1.36
5G_BG1_k528_n704 | 1.57 | 1.68 | 1.41 | 1.34
5G_BG1_k1056_n1408 | 1.72 | 5.20 | 1.86 | 1.78
mean | 1.67 | 2.02 | 1.61 | 1.50

Energy, 5x40:

code | BP-GNN | SGT | SGT-EEC | SGT-EEC50
---|---|---|---|---|
mackay_96_48 | 1.04 | 0.92 | 0.90 | 0.90
5G_BG2_k64_n128 | 3.43 | 3.43 | 3.43 | 3.39
ccsds_128_64 | 2.88 | 1.22 | 2.49 | 1.26
mackay_204_102 | 3.55 | 3.46 | 3.42 | 3.39
5G_BG2_k128_n256 | 3.03 | 2.89 | 2.94 | 2.76
mackay_408_204 | 3.05 | 3.03 | 3.01 | 2.79
5G_BG2_k256_n512 | 2.54 | 2.98 | 2.23 | 2.12
wimax_576_288 | 2.05 | 2.46 | 2.46 | 2.30
5G_BG1_k528_n704 | 2.10 | 2.00 | 1.35 | 1.34
5G_BG1_k1056_n1408 | 1.08 | 1.11 | 1.13 | 1.10
mean | 2.29 | 2.13 | 2.13 | 1.93

## GPU memory

code | SGT train [MB] (batch) | SGT-EEC train [MB] (batch) | SGT-EEC50 train [MB] (batch) | SGT max batch | SGT-EEC max batch | SGT-EEC50 max batch
---|---|---|---|---|---|---|
mackay_96_48 | 529 (256) | 994 (256) | 725 (256) | 4096 | 2048 | 4096
5G_BG2_k64_n128 | 954 (256) | 1631 (256) | 1182 (256) | 2048 | 2048 | 2048
ccsds_128_64 | 794 (256) | 1505 (256) | 1146 (256) | 4096 | 2048 | 2048
mackay_204_102 | 1384 (256) | 2119 (256) | 1554 (256) | 2048 | 1024 | 2048
5G_BG2_k128_n256 | 2439 (256) | 3230 (256) | 2368 (256) | 1024 | 1024 | 1024
mackay_408_204 | 3816 (256) | 4295 (256) | 3120 (256) | 512 | 512 | 1024
5G_BG2_k256_n512 | 6690 (256) | 6188 (256) | 4575 (256) | 512 | 512 | 512
wimax_576_288 | 6660 (256) | 6110 (256) | 4496 (256) | 512 | 512 | 512
5G_BG1_k528_n704 | 5445 (128) | 4423 (128) | 3347 (128) | 256 | 256 | 512
5G_BG1_k1056_n1408 | 4614 (32) | 2209 (32) | 1671 (32) | 64 | 128 | 256
