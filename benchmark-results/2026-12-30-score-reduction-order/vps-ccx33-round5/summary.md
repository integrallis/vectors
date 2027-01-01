# Round 5 (ccx33): main vs default (1ff25aa9, subclass design) vs det

## default vs main

| benchmark | unit | forks b/c | main median [min, max] | default median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 56.52 [54.03, 59.68] | 48.12 [46.57, 54.26] | 0.851 | 0.00 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 5.93 [5.71, 6.081] | 6.171 [5.912, 6.775] | 1.041 | 0.89 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 23.92 [22.7, 25.69] | 24.32 [23.41, 27.05] | 1.017 | 0.70 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 12.91 [12.39, 13.43] | 12.76 [12.24, 14.16] | 0.989 | 0.50 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 68.66 [66.25, 69.36] | 69.75 [66.94, 77.1] | 1.016 | 0.82 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 10.36 [9.972, 11.37] | 12.5 [11.88, 13.19] | 1.206 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 36.63 [34.69, 38.72] | 38.44 [37.17, 42.18] | 1.049 | 0.96 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 19.9 [19.36, 21.89] | 22.67 [22.06, 24.68] | 1.139 | 1.00 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 71.61 [68.99, 76.65] | 71.38 [69.05, 77.63] | 0.997 | 0.44 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 10.24 [9.93, 10.96] | 12.07 [11.76, 13.25] | 1.179 | 1.00 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 37.27 [35.9, 40.87] | 43.21 [39.73, 44.38] | 1.159 | 0.97 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 20.13 [19.35, 21.02] | 23.55 [22.29, 25.12] | 1.170 | 1.00 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.774 [1.72, 1.837] | 1.673 [1.612, 1.792] | 0.943 | 0.84 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 21.95 [21.26, 22.59] | 20.92 [19.17, 22.38] | 0.953 | 0.88 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 9.538 [9.248, 9.886] | 9.531 [8.692, 9.959] | 0.999 | 0.54 |

## det vs main

| benchmark | unit | forks b/c | main median [min, max] | det median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 56.52 [54.03, 59.68] | 56.99 [55.7, 62.4] | 1.008 | 0.58 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 5.93 [5.71, 6.081] | 6.241 [5.93, 6.641] | 1.052 | 0.94 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 23.92 [22.7, 25.69] | 23.81 [23.39, 25.5] | 0.995 | 0.49 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 12.91 [12.39, 13.43] | 13.58 [13.24, 14.62] | 1.053 | 0.96 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 68.66 [66.25, 69.36] | 70.93 [67.66, 75.89] | 1.033 | 0.95 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 10.36 [9.972, 11.37] | 11.96 [11.61, 12.12] | 1.154 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 36.63 [34.69, 38.72] | 38.05 [37.1, 38.64] | 1.039 | 0.92 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 19.9 [19.36, 21.89] | 22.3 [21.8, 22.96] | 1.121 | 1.00 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 71.61 [68.99, 76.65] | 69.14 [68.43, 70.98] | 0.965 | 0.16 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 10.24 [9.93, 10.96] | 11.46 [9.633, 12.23] | 1.119 | 0.77 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 37.27 [35.9, 40.87] | 39 [37.79, 39.76] | 1.046 | 0.90 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 20.13 [19.35, 21.02] | 22.33 [21.67, 22.63] | 1.109 | 1.00 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.774 [1.72, 1.837] | 2.115 [2.084, 2.175] | 1.192 | 0.00 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 21.95 [21.26, 22.59] | 21.52 [21.01, 22.23] | 0.980 | 0.78 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 9.538 [9.248, 9.886] | 9.829 [9.699, 10.15] | 1.031 | 0.07 |

