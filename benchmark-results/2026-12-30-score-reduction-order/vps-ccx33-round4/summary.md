# Round 4 (ccx33): main vs pr (candB 0923363a) vs G2 (d05bd9ea)

## pr vs main

| benchmark | unit | forks b/c | main median [min, max] | pr median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 56.78 [56.38, 62.07] | 62.24 [56.5, 62.48] | 1.096 | 0.79 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 6.069 [5.951, 6.562] | 6.492 [5.873, 6.576] | 1.070 | 0.52 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 24.34 [23.86, 26.5] | 25.83 [22.9, 25.92] | 1.061 | 0.44 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 13.34 [12.75, 14.37] | 13.99 [12.49, 14.04] | 1.048 | 0.48 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 70.51 [65.73, 77.05] | 77.09 [70.19, 77.78] | 1.093 | 0.78 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 10.57 [10.37, 11.41] | 11.44 [9.851, 12.59] | 1.082 | 0.72 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 37.34 [36.41, 40.06] | 40.13 [36.65, 40.4] | 1.075 | 0.73 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 20.37 [20.19, 22.09] | 22.12 [21.42, 23.13] | 1.086 | 0.88 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 74.67 [72.19, 79.97] | 75.41 [68.73, 75.92] | 1.010 | 0.42 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 11.43 [10.46, 11.46] | 11.46 [10.32, 12.66] | 1.002 | 0.68 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 39.95 [38.03, 41.67] | 39.75 [36.36, 39.92] | 0.995 | 0.28 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 22.13 [20.24, 22.27] | 21.72 [19.85, 21.84] | 0.982 | 0.22 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.598 [1.591, 1.754] | 1.935 [1.918, 2.127] | 1.211 | 0.00 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 19.66 [19.25, 21.52] | 19.58 [19.36, 21.37] | 0.996 | 0.52 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 8.753 [8.66, 9.556] | 8.918 [8.749, 9.888] | 1.019 | 0.24 |

## G2 vs main

| benchmark | unit | forks b/c | main median [min, max] | G2 median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 56.78 [56.38, 62.07] | 57.5 [51.99, 57.74] | 1.013 | 0.44 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 6.069 [5.951, 6.562] | 6.474 [5.926, 6.534] | 1.067 | 0.51 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 24.34 [23.86, 26.5] | 25.7 [23.6, 25.85] | 1.056 | 0.44 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 13.34 [12.75, 14.37] | 13.75 [12.92, 14.16] | 1.031 | 0.54 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 70.51 [65.73, 77.05] | 77.73 [71.44, 78.07] | 1.102 | 0.89 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 10.57 [10.37, 11.41] | 11.47 [10.13, 12.7] | 1.085 | 0.76 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 37.34 [36.41, 40.06] | 40.53 [37.3, 40.64] | 1.085 | 0.87 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 20.37 [20.19, 22.09] | 21.96 [19.06, 23.14] | 1.078 | 0.70 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 74.67 [72.19, 79.97] | 74.95 [68.42, 75.18] | 1.004 | 0.36 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 11.43 [10.46, 11.46] | 11.52 [9.674, 12.62] | 1.007 | 0.67 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 39.95 [38.03, 41.67] | 40.21 [36.68, 40.34] | 1.007 | 0.38 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 22.13 [20.24, 22.27] | 21.87 [20, 21.95] | 0.989 | 0.31 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.598 [1.591, 1.754] | 1.659 [1.65, 1.797] | 1.038 | 0.22 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 19.66 [19.25, 21.52] | 122.5 [18.92, 124.7] | 6.230 | 0.12 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 8.753 [8.66, 9.556] | 8.732 [8.642, 9.56] | 0.998 | 0.64 |

## G2 vs pr

| benchmark | unit | forks b/c | pr median [min, max] | G2 median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 62.24 [56.5, 62.48] | 57.5 [51.99, 57.74] | 0.924 | 0.22 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 6.492 [5.873, 6.576] | 6.474 [5.926, 6.534] | 0.997 | 0.43 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 25.83 [22.9, 25.92] | 25.7 [23.6, 25.85] | 0.995 | 0.38 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 13.99 [12.49, 14.04] | 13.75 [12.92, 14.16] | 0.983 | 0.64 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 77.09 [70.19, 77.78] | 77.73 [71.44, 78.07] | 1.008 | 0.73 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 11.44 [9.851, 12.59] | 11.47 [10.13, 12.7] | 1.002 | 0.55 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 40.13 [36.65, 40.4] | 40.53 [37.3, 40.64] | 1.010 | 0.75 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 22.12 [21.42, 23.13] | 21.96 [19.06, 23.14] | 0.993 | 0.41 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 75.41 [68.73, 75.92] | 74.95 [68.42, 75.18] | 0.994 | 0.36 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 11.46 [10.32, 12.66] | 11.52 [9.674, 12.62] | 1.005 | 0.48 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 39.75 [36.36, 39.92] | 40.21 [36.68, 40.34] | 1.012 | 0.79 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 21.72 [19.85, 21.84] | 21.87 [20, 21.95] | 1.007 | 0.74 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.935 [1.918, 2.127] | 1.659 [1.65, 1.797] | 0.857 | 1.00 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 19.58 [19.36, 21.37] | 122.5 [18.92, 124.7] | 6.256 | 0.12 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 8.918 [8.749, 9.888] | 8.732 [8.642, 9.56] | 0.979 | 0.78 |

