# Round 6 (ccx33): main 99ea9718 vs default (957a8e8c) vs det (957a8e8c + -Dvectors.deterministicScores=true)

## default vs main

| benchmark | unit | forks b/c | main median [min, max] | default median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 61.69 [60.99, 62.11] | 53.93 [53.18, 54.28] | 0.874 | 0.00 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 6.529 [6.475, 6.595] | 6.681 [6.625, 6.745] | 1.023 | 1.00 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 26.24 [26.13, 26.38] | 26.8 [26.6, 27.01] | 1.021 | 1.00 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 14.3 [14.18, 14.38] | 14.03 [13.92, 14.09] | 0.981 | 0.00 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 76.08 [75.59, 76.78] | 75.89 [75.17, 76.62] | 0.998 | 0.32 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 11.35 [11.3, 11.4] | 13.11 [13.07, 13.18] | 1.155 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 39.77 [39.52, 39.93] | 41.62 [41.37, 41.92] | 1.046 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 21.92 [21.75, 22] | 24.5 [24.3, 24.66] | 1.118 | 1.00 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 79.23 [78.29, 79.85] | 78.15 [77.87, 78.49] | 0.986 | 0.03 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 11.39 [11.33, 11.45] | 13.25 [13.17, 13.29] | 1.163 | 1.00 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 41.24 [40.98, 41.47] | 44.13 [43.81, 44.22] | 1.070 | 1.00 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 22.06 [21.95, 22.2] | 24.86 [24.79, 24.95] | 1.127 | 1.00 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.601 [1.594, 1.604] | 1.606 [1.6, 1.613] | 1.003 | 0.11 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 19.65 [19.44, 20.38] | 19.53 [19.22, 19.71] | 0.994 | 0.77 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 8.732 [8.68, 8.769] | 8.73 [8.657, 8.758] | 1.000 | 0.66 |

## det vs main

| benchmark | unit | forks b/c | main median [min, max] | det median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 61.69 [60.99, 62.11] | 62.26 [61.83, 62.71] | 1.009 | 0.96 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 6.529 [6.475, 6.595] | 6.65 [6.596, 6.685] | 1.019 | 1.00 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 26.24 [26.13, 26.38] | 26.28 [26.02, 26.34] | 1.002 | 0.55 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 14.3 [14.18, 14.38] | 14.71 [14.64, 14.8] | 1.029 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 76.08 [75.59, 76.78] | 76.08 [75.63, 76.4] | 1.000 | 0.41 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 11.35 [11.3, 11.4] | 13.1 [13, 13.14] | 1.154 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 39.77 [39.52, 39.93] | 41.79 [41.52, 42.08] | 1.051 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 21.92 [21.75, 22] | 24.47 [24.3, 24.59] | 1.116 | 1.00 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 79.23 [78.29, 79.85] | 76.3 [74.85, 76.67] | 0.963 | 0.00 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 11.39 [11.33, 11.45] | 11.69 [10.65, 13.14] | 1.026 | 0.76 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 41.24 [40.98, 41.47] | 42.59 [41.94, 42.94] | 1.033 | 1.00 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 22.06 [21.95, 22.2] | 24.49 [24.15, 24.55] | 1.110 | 1.00 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.601 [1.594, 1.604] | 1.939 [1.929, 1.951] | 1.211 | 0.00 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 19.65 [19.44, 20.38] | 19.85 [19.36, 20.4] | 1.010 | 0.33 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 8.732 [8.68, 8.769] | 9.062 [8.883, 9.101] | 1.038 | 0.00 |

## det vs default

| benchmark | unit | forks b/c | default median [min, max] | det median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 53.93 [53.18, 54.28] | 62.26 [61.83, 62.71] | 1.154 | 1.00 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 6.681 [6.625, 6.745] | 6.65 [6.596, 6.685] | 0.995 | 0.27 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 26.8 [26.6, 27.01] | 26.28 [26.02, 26.34] | 0.981 | 0.00 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 14.03 [13.92, 14.09] | 14.71 [14.64, 14.8] | 1.049 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 75.89 [75.17, 76.62] | 76.08 [75.63, 76.4] | 1.002 | 0.56 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 13.11 [13.07, 13.18] | 13.1 [13, 13.14] | 0.999 | 0.29 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 41.62 [41.37, 41.92] | 41.79 [41.52, 42.08] | 1.004 | 0.69 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 24.5 [24.3, 24.66] | 24.47 [24.3, 24.59] | 0.999 | 0.41 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 78.15 [77.87, 78.49] | 76.3 [74.85, 76.67] | 0.976 | 0.00 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 13.25 [13.17, 13.29] | 11.69 [10.65, 13.14] | 0.882 | 0.00 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 44.13 [43.81, 44.22] | 42.59 [41.94, 42.94] | 0.965 | 0.00 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 24.86 [24.79, 24.95] | 24.49 [24.15, 24.55] | 0.985 | 0.00 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.606 [1.6, 1.613] | 1.939 [1.929, 1.951] | 1.207 | 0.00 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 19.53 [19.22, 19.71] | 19.85 [19.36, 20.4] | 1.017 | 0.08 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 8.73 [8.657, 8.758] | 9.062 [8.883, 9.101] | 1.038 | 0.00 |

