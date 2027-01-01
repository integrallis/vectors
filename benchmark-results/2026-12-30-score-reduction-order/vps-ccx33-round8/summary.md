# Round 8 (ccx33)

Ratio of per-fork medians, P(numerator fork better), * = non-null under the rule.

## Part A: old harness (arm name = worktree dir), every arm = main 3dd5b659

```
cell                              det/main        default/main
Cosine 100                0.998 P0.44         0.867 P0.00*    
Cosine 384                1.016 P0.96*        1.018 P0.95*    
Cosine 768                1.056 P1.00*        0.979 P0.12     
Cosine 1536               1.023 P1.00*        1.017 P0.95*    
DotProduct 100            1.013 P0.74         1.002 P0.53     
DotProduct 384            1.048 P1.00*        1.049 P1.00*    
DotProduct 768            1.136 P1.00*        1.128 P1.00*    
DotProduct 1536           1.153 P1.00*        1.154 P1.00*    
L2Distance 100            1.029 P0.89         0.978 P0.08*    
L2Distance 384            1.065 P1.00*        1.061 P1.00*    
L2Distance 768            1.124 P1.00*        1.125 P1.00*    
L2Distance 1536           1.158 P1.00*        1.169 P1.00*    
matVec 128                1.000 P0.56         0.993 P0.70     
matVec 768                0.997 P0.64         0.993 P0.77     
matVec 1536               0.998 P0.54         0.989 P0.71     
```

## Part B: fixed harness (equal-length dirs arm01..arm04)

```
cell                           mainB/mainA       default/mainA       default/mainB           det/mainA           det/mainB
Cosine 100                0.997 P0.44         0.985 P0.22         0.987 P0.16         0.981 P0.17         0.984 P0.10     
Cosine 384                0.998 P0.37         0.976 P0.12         0.978 P0.15         0.959 P0.00*        0.961 P0.00*    
Cosine 768                0.994 P0.34         0.979 P0.09*        0.985 P0.18         0.932 P0.00*        0.938 P0.00*    
Cosine 1536               0.990 P0.34         0.975 P0.14         0.985 P0.20         0.967 P0.08*        0.977 P0.12     
DotProduct 100            0.991 P0.43         0.984 P0.27         0.993 P0.24         0.947 P0.05*        0.956 P0.00*    
DotProduct 384            0.981 P0.35         0.975 P0.21         0.993 P0.33         0.934 P0.09*        0.952 P0.04*    
DotProduct 768            0.981 P0.28         0.971 P0.23         0.990 P0.40         0.947 P0.04*        0.965 P0.08*    
DotProduct 1536           0.971 P0.24         0.977 P0.32         1.006 P0.75         0.954 P0.15         0.982 P0.34     
L2Distance 100            0.951 P0.16         0.983 P0.27         1.033 P0.76         0.903 P0.00*        0.949 P0.05*    
L2Distance 384            0.975 P0.15         0.980 P0.20         1.005 P0.62         0.928 P0.00*        0.952 P0.11     
L2Distance 768            0.964 P0.06*        0.978 P0.11         1.015 P0.66         0.953 P0.00*        0.989 P0.25     
L2Distance 1536           0.969 P0.16         0.979 P0.10         1.010 P0.63         0.993 P0.43         1.024 P0.62     
matVec 128                1.012 P0.07*        1.020 P0.30         1.008 P0.45         1.250 P0.00*        1.235 P0.00*    
matVec 768                1.009 P0.20         1.010 P0.30         1.002 P0.52         1.045 P0.00*        1.036 P0.04*    
matVec 1536               1.008 P0.34         1.016 P0.26         1.008 P0.38         1.007 P0.34         0.999 P0.50     
```
