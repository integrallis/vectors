| dataset | phase | b | forks A/B | A median ms [min, max] | B median ms [min, max] | B/A | P(B slower) | verdict |
|---|---|---|---|---|---|---|---|---|
| gaussian-65536 | reopen | all | 5/5 | 30.17 [29.27, 30.69] | 34.09 [33.40, 34.78] | 1.130 | 1.00 | MATERIAL |
| gaussian-65536 | copyingAppend | 1 | 5/5 | 189.69 [170.57, 208.47] | 178.99 [167.31, 205.15] | 0.944 | 0.48 | ok |
| gaussian-65536 | copyingAppend | 32 | 5/5 | 192.13 [178.75, 209.89] | 191.59 [173.30, 198.60] | 0.997 | 0.36 | ok |
| gaussian-65536 | copyingAppend | 1024 | 5/5 | 338.91 [320.30, 347.33] | 317.59 [313.30, 328.45] | 0.937 | 0.08 | faster |
| gaussian-65536 | inPlaceAppend | 1 | 5/5 | 69.59 [68.36, 71.94] | 73.31 [69.25, 75.87] | 1.053 | 0.88 | ok |
| gaussian-65536 | inPlaceAppend | 32 | 5/5 | 71.66 [69.31, 75.54] | 76.97 [75.03, 86.96] | 1.074 | 0.96 | ok |
| gaussian-65536 | inPlaceAppend | 1024 | 5/5 | 211.25 [209.67, 216.49] | 219.74 [214.32, 222.38] | 1.040 | 0.92 | ok |
| glove-65536 | reopen | all | 5/5 | 31.70 [31.06, 32.34] | 36.38 [34.77, 36.73] | 1.148 | 1.00 | MATERIAL |
| glove-65536 | copyingAppend | 1 | 5/5 | 333.61 [252.93, 381.49] | 259.56 [240.61, 333.62] | 0.778 | 0.20 | ok |
| glove-65536 | copyingAppend | 32 | 5/5 | 327.75 [262.49, 341.34] | 310.02 [241.34, 334.77] | 0.946 | 0.40 | ok |
| glove-65536 | copyingAppend | 1024 | 5/5 | 473.90 [446.40, 512.47] | 508.24 [458.11, 522.24] | 1.072 | 0.76 | ok |
| glove-65536 | inPlaceAppend | 1 | 5/5 | 67.67 [67.46, 69.43] | 74.21 [71.15, 74.49] | 1.097 | 1.00 | ok |
| glove-65536 | inPlaceAppend | 32 | 5/5 | 71.85 [70.54, 74.50] | 77.25 [76.79, 79.18] | 1.075 | 1.00 | ok |
| glove-65536 | inPlaceAppend | 1024 | 5/5 | 266.92 [258.85, 281.48] | 271.43 [267.95, 275.65] | 1.017 | 0.80 | ok |

arm A: (graph-tree.bin present, non-empty) seen = [('false', False)]
arm B: (graph-tree.bin present, non-empty) seen = [('true', True)]
