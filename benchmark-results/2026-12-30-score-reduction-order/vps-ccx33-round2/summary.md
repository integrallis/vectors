# Round 2 (ccx33): main vs pr vs candB

## pr vs main

| benchmark | unit | forks b/c | main median [min, max] | pr median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 48.72 [47.96, 48.93] | 37.29 [37.11, 37.67] | 0.765 | 0.00 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 5.351 [5.305, 5.384] | 5.203 [5.157, 5.273] | 0.972 | 0.00 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 21.92 [21.76, 22.18] | 20.05 [19.86, 20.14] | 0.915 | 0.00 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 10.82 [10.72, 10.99] | 10.35 [10.23, 10.64] | 0.957 | 0.00 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 65.21 [64.3, 65.46] | 65.78 [65.25, 66.06] | 1.009 | 0.97 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 9.757 [9.731, 9.769] | 9.767 [9.166, 10.98] | 1.001 | 0.54 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 30.38 [30.09, 30.44] | 30.6 [30.22, 30.65] | 1.007 | 0.88 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 18.01 [17.87, 18.05] | 18.08 [17.98, 18.12] | 1.004 | 0.86 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 65.31 [64.02, 65.45] | 60.66 [59.89, 60.91] | 0.929 | 0.00 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 9.753 [9.575, 9.762] | 9.536 [9.35, 10.64] | 0.978 | 0.47 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 31.59 [31.35, 31.65] | 30.3 [30.13, 30.37] | 0.959 | 0.00 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 18.11 [18.01, 18.13] | 17.66 [17.56, 17.69] | 0.975 | 0.00 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.73 [1.724, 1.754] | 2.419 [2.394, 2.449] | 1.398 | 0.00 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 20.75 [20.58, 20.81] | 21.3 [21.06, 21.52] | 1.027 | 0.00 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 8.051 [8.014, 8.145] | 8.546 [8.446, 8.776] | 1.061 | 0.00 |

## candB vs main

| benchmark | unit | forks b/c | main median [min, max] | candB median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 48.72 [47.96, 48.93] | 50.3 [49.79, 50.52] | 1.032 | 1.00 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 5.351 [5.305, 5.384] | 5.366 [5.311, 5.39] | 1.003 | 0.62 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 21.92 [21.76, 22.18] | 20.68 [20.39, 21.2] | 0.944 | 0.00 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 10.82 [10.72, 10.99] | 10.8 [10.71, 10.93] | 0.999 | 0.47 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 65.21 [64.3, 65.46] | 67.46 [66.16, 67.73] | 1.035 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 9.757 [9.731, 9.769] | 9.768 [9.46, 10.95] | 1.001 | 0.56 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 30.38 [30.09, 30.44] | 30.66 [30.58, 30.72] | 1.009 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 18.01 [17.87, 18.05] | 18.11 [17.26, 19.45] | 1.006 | 0.90 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 65.31 [64.02, 65.45] | 61.66 [60.88, 61.86] | 0.944 | 0.00 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 9.753 [9.575, 9.762] | 10.49 [9.266, 10.79] | 1.075 | 0.59 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 31.59 [31.35, 31.65] | 30.53 [30.25, 30.57] | 0.966 | 0.00 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 18.11 [18.01, 18.13] | 17.74 [17.04, 17.77] | 0.980 | 0.00 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 1.73 [1.724, 1.754] | 2.094 [2.085, 2.102] | 1.210 | 0.00 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 20.75 [20.58, 20.81] | 20.98 [20.79, 21.38] | 1.011 | 0.01 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 8.051 [8.014, 8.145] | 8.177 [8.153, 8.475] | 1.016 | 0.00 |

## candB vs pr

| benchmark | unit | forks b/c | pr median [min, max] | candB median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 37.29 [37.11, 37.67] | 50.3 [49.79, 50.52] | 1.349 | 1.00 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 5.203 [5.157, 5.273] | 5.366 [5.311, 5.39] | 1.031 | 1.00 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 20.05 [19.86, 20.14] | 20.68 [20.39, 21.2] | 1.032 | 1.00 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 10.35 [10.23, 10.64] | 10.8 [10.71, 10.93] | 1.044 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 65.78 [65.25, 66.06] | 67.46 [66.16, 67.73] | 1.025 | 1.00 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 9.767 [9.166, 10.98] | 9.768 [9.46, 10.95] | 1.000 | 0.47 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 30.6 [30.22, 30.65] | 30.66 [30.58, 30.72] | 1.002 | 0.87 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 18.08 [17.98, 18.12] | 18.11 [17.26, 19.45] | 1.002 | 0.77 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 60.66 [59.89, 60.91] | 61.66 [60.88, 61.86] | 1.016 | 1.00 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 9.536 [9.35, 10.64] | 10.49 [9.266, 10.79] | 1.100 | 0.63 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 30.3 [30.13, 30.37] | 30.53 [30.25, 30.57] | 1.008 | 0.94 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 17.66 [17.56, 17.69] | 17.74 [17.04, 17.77] | 1.004 | 0.81 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 2.419 [2.394, 2.449] | 2.094 [2.085, 2.102] | 0.866 | 1.00 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 21.3 [21.06, 21.52] | 20.98 [20.79, 21.38] | 0.985 | 0.93 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 8.546 [8.446, 8.776] | 8.177 [8.153, 8.475] | 0.957 | 0.97 |

