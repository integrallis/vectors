| benchmark | unit | forks b/c | baseline median [min, max] | candidate median [min, max] | c/b | P(c better) |
|---|---|---|---|---|---|---|
| DistanceKernelBenchmark.simdCosine dim=100 | ops/us (thrpt) | 15/15 | 6.041 [3.515, 7.58] | 4.014 [0.9824, 7.414] | 0.665 | 0.17 |
| DistanceKernelBenchmark.simdCosine dim=1536 | ops/us (thrpt) | 15/15 | 0.9398 [0.5089, 2.065] | 1.159 [1.04, 1.591] | 1.234 | 0.68 |
| DistanceKernelBenchmark.simdCosine dim=384 | ops/us (thrpt) | 15/15 | 3.504 [3.016, 5.824] | 3.142 [2.636, 4.043] | 0.897 | 0.28 |
| DistanceKernelBenchmark.simdCosine dim=768 | ops/us (thrpt) | 15/15 | 2.284 [1.439, 2.91] | 2.178 [1.27, 2.913] | 0.954 | 0.44 |
| DistanceKernelBenchmark.simdDotProduct dim=100 | ops/us (thrpt) | 15/15 | 8.607 [4.592, 13.78] | 5.816 [4.201, 7.44] | 0.676 | 0.21 |
| DistanceKernelBenchmark.simdDotProduct dim=1536 | ops/us (thrpt) | 15/15 | 1.613 [1.141, 2.589] | 1.505 [0.8234, 3.297] | 0.933 | 0.39 |
| DistanceKernelBenchmark.simdDotProduct dim=384 | ops/us (thrpt) | 15/15 | 4.92 [3.452, 8.013] | 3.068 [2.883, 7.019] | 0.623 | 0.20 |
| DistanceKernelBenchmark.simdDotProduct dim=768 | ops/us (thrpt) | 15/15 | 3.417 [2.478, 5.265] | 2.092 [1.306, 5.508] | 0.612 | 0.22 |
| DistanceKernelBenchmark.simdL2Distance dim=100 | ops/us (thrpt) | 15/15 | 5.925 [3.712, 10.73] | 5.887 [3.915, 7.734] | 0.994 | 0.44 |
| DistanceKernelBenchmark.simdL2Distance dim=1536 | ops/us (thrpt) | 15/15 | 1.551 [0.7986, 3.675] | 1.675 [0.8698, 2.698] | 1.081 | 0.56 |
| DistanceKernelBenchmark.simdL2Distance dim=384 | ops/us (thrpt) | 15/15 | 4.707 [1.828, 14.44] | 4.224 [2.607, 5.835] | 0.897 | 0.46 |
| DistanceKernelBenchmark.simdL2Distance dim=768 | ops/us (thrpt) | 15/15 | 2.866 [1.525, 7.307] | 2.489 [1.718, 3.61] | 0.868 | 0.40 |
| MatVecBenchmark.matVecDot_fused dim=128,k=256 | us/op (avgt) | 15/15 | 14.41 [7.614, 19.21] | 13.18 [7.188, 118.2] | 0.914 | 0.52 |
| MatVecBenchmark.matVecDot_fused dim=1536,k=256 | us/op (avgt) | 15/15 | 179.4 [105.4, 258.2] | 123.3 [67.77, 169.3] | 0.687 | 0.84 |
| MatVecBenchmark.matVecDot_fused dim=768,k=256 | us/op (avgt) | 15/15 | 97.55 [59.45, 116.6] | 77.57 [35.14, 115.7] | 0.795 | 0.72 |
