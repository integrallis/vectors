# Round 7 (ccx33) bisect: every arm against mainA and mainB

## mainB vs mainA

| benchmark | unit | forks b/c | mainA median [min, max] | mainB median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 56.3 [55.68, 62.06] | 55.5 [54.59, 56.88] | 0.986 | 0.24 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 5.937 [5.804, 6.162] | 5.812 [5.776, 5.883] | 0.979 | 0.07 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 23.88 [23.58, 26.41] | 23.77 [23.36, 25.02] | 0.995 | 0.28 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 13.04 [12.87, 14.35] | 12.84 [12.51, 13.05] | 0.985 | 0.10 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 68.81 [65.89, 75.5] | 67.89 [67.09, 68.72] | 0.987 | 0.25 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 10.3 [10.04, 10.84] | 10.1 [9.711, 10.37] | 0.980 | 0.23 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 36.1 [35.56, 36.69] | 35.83 [34.8, 36.5] | 0.992 | 0.29 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 19.87 [19.28, 20.21] | 19.74 [18.94, 20.07] | 0.994 | 0.25 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 71.2 [69.82, 76.46] | 70.41 [68.31, 71.88] | 0.989 | 0.26 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 10.34 [9.924, 10.61] | 10.18 [9.991, 10.31] | 0.985 | 0.27 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 37.14 [36.07, 41.26] | 36.77 [35.76, 37.19] | 0.990 | 0.23 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 19.97 [19.24, 20.69] | 19.78 [19.23, 19.95] | 0.990 | 0.27 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.77 [1.745, 1.778] | 1.781 [1.76, 1.83] | 1.006 | 0.23 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 21.87 [21.29, 22.88] | 21.96 [21.43, 22.48] | 1.004 | 0.44 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 9.717 [9.462, 9.96] | 9.715 [9.654, 9.911] | 1.000 | 0.48 |

## det vs mainA

| benchmark | unit | forks b/c | mainA median [min, max] | det median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 56.3 [55.68, 62.06] | 55.84 [55.23, 56.68] | 0.992 | 0.29 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 5.937 [5.804, 6.162] | 6.07 [5.87, 6.272] | 1.022 | 0.76 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 23.88 [23.58, 26.41] | 24.29 [23.81, 24.67] | 1.017 | 0.66 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 13.04 [12.87, 14.35] | 13.59 [13.31, 14.01] | 1.042 | 0.67 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 68.81 [65.89, 75.5] | 69.8 [66.47, 71.8] | 1.014 | 0.70 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 10.3 [10.04, 10.84] | 11.73 [11.45, 12.01] | 1.139 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 36.1 [35.56, 36.69] | 38 [36.98, 38.23] | 1.053 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 19.87 [19.28, 20.21] | 22.27 [21.4, 22.66] | 1.121 | 1.00 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 71.2 [69.82, 76.46] | 72.4 [70.83, 73.69] | 1.017 | 0.65 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 10.34 [9.924, 10.61] | 11.93 [11.72, 12] | 1.154 | 1.00 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 37.14 [36.07, 41.26] | 39.21 [38.33, 40.14] | 1.056 | 0.80 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 19.97 [19.24, 20.69] | 22.36 [22.02, 22.56] | 1.120 | 1.00 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.77 [1.745, 1.778] | 1.793 [1.767, 1.8] | 1.013 | 0.17 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 21.87 [21.29, 22.88] | 21.94 [21.33, 22.17] | 1.003 | 0.49 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 9.717 [9.462, 9.96] | 9.675 [9.608, 9.898] | 0.996 | 0.51 |

## det vs mainB

| benchmark | unit | forks b/c | mainB median [min, max] | det median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 55.5 [54.59, 56.88] | 55.84 [55.23, 56.68] | 1.006 | 0.63 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 5.812 [5.776, 5.883] | 6.07 [5.87, 6.272] | 1.044 | 0.99 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 23.77 [23.36, 25.02] | 24.29 [23.81, 24.67] | 1.022 | 0.89 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 12.84 [12.51, 13.05] | 13.59 [13.31, 14.01] | 1.058 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 67.89 [67.09, 68.72] | 69.8 [66.47, 71.8] | 1.028 | 0.89 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 10.1 [9.711, 10.37] | 11.73 [11.45, 12.01] | 1.162 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 35.83 [34.8, 36.5] | 38 [36.98, 38.23] | 1.061 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 19.74 [18.94, 20.07] | 22.27 [21.4, 22.66] | 1.128 | 1.00 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 70.41 [68.31, 71.88] | 72.4 [70.83, 73.69] | 1.028 | 0.91 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 10.18 [9.991, 10.31] | 11.93 [11.72, 12] | 1.172 | 1.00 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 36.77 [35.76, 37.19] | 39.21 [38.33, 40.14] | 1.066 | 1.00 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 19.78 [19.23, 19.95] | 22.36 [22.02, 22.56] | 1.131 | 1.00 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.781 [1.76, 1.83] | 1.793 [1.767, 1.8] | 1.006 | 0.50 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 21.96 [21.43, 22.48] | 21.94 [21.33, 22.17] | 0.999 | 0.56 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 9.715 [9.654, 9.911] | 9.675 [9.608, 9.898] | 0.996 | 0.63 |

## prov vs mainA

| benchmark | unit | forks b/c | mainA median [min, max] | prov median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 56.3 [55.68, 62.06] | 55.25 [54.65, 56.33] | 0.981 | 0.13 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 5.937 [5.804, 6.162] | 5.816 [5.704, 6.008] | 0.980 | 0.20 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 23.88 [23.58, 26.41] | 23.66 [23.25, 23.92] | 0.991 | 0.18 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 13.04 [12.87, 14.35] | 12.85 [12.6, 13.03] | 0.986 | 0.10 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 68.81 [65.89, 75.5] | 68.33 [66.65, 69.63] | 0.993 | 0.38 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 10.3 [10.04, 10.84] | 10.18 [10.11, 10.39] | 0.989 | 0.38 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 36.1 [35.56, 36.69] | 35.9 [35.08, 36.67] | 0.994 | 0.36 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 19.87 [19.28, 20.21] | 19.85 [19.36, 20.67] | 0.999 | 0.42 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 71.2 [69.82, 76.46] | 71.29 [69.69, 72.1] | 1.001 | 0.48 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 10.34 [9.924, 10.61] | 10.4 [10.17, 10.45] | 1.005 | 0.61 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 37.14 [36.07, 41.26] | 37.21 [36.49, 37.93] | 1.002 | 0.48 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 19.97 [19.24, 20.69] | 20.08 [19.59, 20.62] | 1.006 | 0.64 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.77 [1.745, 1.778] | 1.765 [1.744, 1.814] | 0.997 | 0.54 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 21.87 [21.29, 22.88] | 21.75 [21.19, 22.4] | 0.995 | 0.61 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 9.717 [9.462, 9.96] | 9.674 [9.541, 9.783] | 0.996 | 0.63 |

## prov vs mainB

| benchmark | unit | forks b/c | mainB median [min, max] | prov median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 55.5 [54.59, 56.88] | 55.25 [54.65, 56.33] | 0.995 | 0.42 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 5.812 [5.776, 5.883] | 5.816 [5.704, 6.008] | 1.001 | 0.53 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 23.77 [23.36, 25.02] | 23.66 [23.25, 23.92] | 0.996 | 0.41 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 12.84 [12.51, 13.05] | 12.85 [12.6, 13.03] | 1.001 | 0.56 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 67.89 [67.09, 68.72] | 68.33 [66.65, 69.63] | 1.007 | 0.64 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 10.1 [9.711, 10.37] | 10.18 [10.11, 10.39] | 1.008 | 0.71 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 35.83 [34.8, 36.5] | 35.9 [35.08, 36.67] | 1.002 | 0.58 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 19.74 [18.94, 20.07] | 19.85 [19.36, 20.67] | 1.005 | 0.66 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 70.41 [68.31, 71.88] | 71.29 [69.69, 72.1] | 1.013 | 0.75 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 10.18 [9.991, 10.31] | 10.4 [10.17, 10.45] | 1.021 | 0.89 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 36.77 [35.76, 37.19] | 37.21 [36.49, 37.93] | 1.012 | 0.78 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 19.78 [19.23, 19.95] | 20.08 [19.59, 20.62] | 1.015 | 0.80 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.781 [1.76, 1.83] | 1.765 [1.744, 1.814] | 0.991 | 0.74 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 21.96 [21.43, 22.48] | 21.75 [21.19, 22.4] | 0.991 | 0.67 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 9.715 [9.654, 9.911] | 9.674 [9.541, 9.783] | 0.996 | 0.74 |

## tests vs mainA

| benchmark | unit | forks b/c | mainA median [min, max] | tests median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 56.3 [55.68, 62.06] | 55.28 [54.56, 56.45] | 0.982 | 0.16 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 5.937 [5.804, 6.162] | 5.827 [5.774, 5.948] | 0.981 | 0.14 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 23.88 [23.58, 26.41] | 23.63 [23.05, 23.81] | 0.989 | 0.08 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 13.04 [12.87, 14.35] | 12.92 [12.6, 13.01] | 0.991 | 0.15 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 68.81 [65.89, 75.5] | 68.34 [66.4, 69.14] | 0.993 | 0.32 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 10.3 [10.04, 10.84] | 10.26 [9.963, 10.35] | 0.997 | 0.34 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 36.1 [35.56, 36.69] | 35.9 [35.32, 36.09] | 0.995 | 0.24 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 19.87 [19.28, 20.21] | 19.63 [19.41, 19.9] | 0.988 | 0.21 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 71.2 [69.82, 76.46] | 70.91 [67.9, 71.9] | 0.996 | 0.43 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 10.34 [9.924, 10.61] | 10.31 [10.21, 10.37] | 0.997 | 0.47 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 37.14 [36.07, 41.26] | 37.08 [36.56, 37.63] | 0.998 | 0.44 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 19.97 [19.24, 20.69] | 19.91 [19.54, 20.22] | 0.997 | 0.53 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.77 [1.745, 1.778] | 1.766 [1.748, 1.783] | 0.998 | 0.62 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 21.87 [21.29, 22.88] | 21.77 [21, 22.64] | 0.996 | 0.52 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 9.717 [9.462, 9.96] | 9.613 [9.484, 9.863] | 0.989 | 0.62 |

## tests vs mainB

| benchmark | unit | forks b/c | mainB median [min, max] | tests median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 55.5 [54.59, 56.88] | 55.28 [54.56, 56.45] | 0.996 | 0.40 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 5.812 [5.776, 5.883] | 5.827 [5.774, 5.948] | 1.003 | 0.62 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 23.77 [23.36, 25.02] | 23.63 [23.05, 23.81] | 0.994 | 0.34 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 12.84 [12.51, 13.05] | 12.92 [12.6, 13.01] | 1.006 | 0.66 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 67.89 [67.09, 68.72] | 68.34 [66.4, 69.14] | 1.007 | 0.58 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 10.1 [9.711, 10.37] | 10.26 [9.963, 10.35] | 1.016 | 0.67 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 35.83 [34.8, 36.5] | 35.9 [35.32, 36.09] | 1.002 | 0.53 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 19.74 [18.94, 20.07] | 19.63 [19.41, 19.9] | 0.994 | 0.50 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 70.41 [68.31, 71.88] | 70.91 [67.9, 71.9] | 1.007 | 0.66 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 10.18 [9.991, 10.31] | 10.31 [10.21, 10.37] | 1.013 | 0.90 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 36.77 [35.76, 37.19] | 37.08 [36.56, 37.63] | 1.008 | 0.76 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 19.78 [19.23, 19.95] | 19.91 [19.54, 20.22] | 1.007 | 0.80 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.781 [1.76, 1.83] | 1.766 [1.748, 1.783] | 0.992 | 0.81 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 21.96 [21.43, 22.48] | 21.77 [21, 22.64] | 0.992 | 0.56 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 9.715 [9.654, 9.911] | 9.613 [9.484, 9.863] | 0.990 | 0.72 |

