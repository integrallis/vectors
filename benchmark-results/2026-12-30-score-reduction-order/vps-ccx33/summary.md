| benchmark | unit | forks b/c | baseline median [min, max] | candidate median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 58.77 [56.62, 62.49] | 43.39 [41.52, 45.82] | 0.738 | 0.00 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 6.298 [6.021, 6.654] | 6.502 [6.007, 6.66] | 1.032 | 0.65 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 26.01 [24.66, 26.85] | 25.01 [23.51, 25.92] | 0.961 | 0.22 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 14.6 [14.05, 15.07] | 13.74 [12.09, 14.01] | 0.941 | 0.00 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 74.62 [71.18, 77.02] | 73.58 [67.19, 75.55] | 0.986 | 0.23 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 12.07 [11.89, 12.71] | 10.73 [9.458, 12.61] | 0.889 | 0.26 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 40.63 [38.27, 41.64] | 39.63 [38.28, 41.12] | 0.975 | 0.35 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 22.83 [22.3, 24.23] | 22.78 [21.43, 24.42] | 0.998 | 0.49 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 74.41 [73.67, 78.94] | 65.32 [61.12, 71.72] | 0.878 | 0.00 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 12.4 [12.17, 13.23] | 11.37 [9.522, 12.36] | 0.917 | 0.05 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 40.66 [39.67, 43.57] | 38.16 [35.98, 41.62] | 0.938 | 0.12 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 24.29 [22.59, 24.87] | 22.58 [21.27, 24.17] | 0.930 | 0.12 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.523 [1.468, 1.563] | 2.441 [2.308, 2.549] | 1.603 | 0.00 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 18.89 [18.03, 19.88] | 21.25 [19.75, 21.94] | 1.125 | 0.01 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 7.592 [7.315, 7.844] | 10.05 [9.498, 10.45] | 1.323 | 0.00 |
