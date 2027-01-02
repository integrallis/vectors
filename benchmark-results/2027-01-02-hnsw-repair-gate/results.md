## raw/runP  host factor 0.960
| dataset | builder | class | gate | A ms | B ms | B/A | delta ms | P(B slower) | budget ms | result | unreachable A / B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clustered-20000 | deterministic | diagnostic | none (baseline unreachable, no budget) | 996.6 | 982.9 | 0.986 | -13.7 | 0.52 |  | n/a (diagnostic) | 3 / 0 |
| clustered-20000 | lockBased | diagnostic | none (baseline unreachable, no budget) | 1009.5 | 1009.7 | 1.000 | 0.2 | 0.44 |  | n/a (diagnostic) | 11 / 0 |
| clustered-20000 | merge | diagnostic | none (baseline unreachable, no budget) | 28.1 | 26.5 | 0.946 | -1.5 | 0.32 |  | n/a (diagnostic) | 13081 / 0 |
| clustered-20000 | sequential | diagnostic | none (baseline unreachable, no budget) | 4450.3 | 4438.7 | 0.997 | -11.6 | 0.40 |  | n/a (diagnostic) | 3 / 0 |
| fashion-20000 | deterministic | realistic | budget | 4870.7 | 4787.5 | 0.983 | -83.2 | 0.48 | 6364.3 | pass | 49 / 0 |
| fashion-20000 | lockBased | realistic | budget | 4410.5 | 4465.3 | 1.012 | 54.8 | 0.44 | 6233.9 | pass | 60 / 0 |
| fashion-20000 | merge | realistic | budget | 167.2 | 133.8 | 0.800 | -33.4 | 0.40 | 147.4 | pass | 67 / 0 |
| fashion-20000 | sequential | realistic | budget | 15983.1 | 16101.9 | 1.007 | 118.8 | 0.56 | 17319.8 | pass | 52 / 0 |
| glove-60000 | deterministic | realistic | ratio | 6793.9 | 7163.1 | 1.054 | 369.2 | 0.60 |  | pass | 0 / 0 |
| glove-60000 | lockBased | realistic | budget | 6962.1 | 7236.5 | 1.039 | 274.4 | 0.68 | 7511.5 | pass | 10 / 0 |
| glove-60000 | merge | realistic | ratio+delta | 135.7 | 138.9 | 1.024 | 3.2 | 0.52 |  | pass | 0 / 0 |
| glove-60000 | sequential | realistic | ratio | 33336.3 | 34430.9 | 1.033 | 1094.6 | 0.52 |  | pass | 0 / 0 |
| tied-4096 | deterministic | diagnostic | none (baseline unreachable, no budget) | 74.9 | 168.2 | 2.247 | 93.4 | 1.00 |  | n/a (diagnostic) | 4046 / 0 |
| tied-4096 | lockBased | diagnostic | none (baseline unreachable, no budget) | 107.3 | 249.3 | 2.323 | 142.0 | 1.00 |  | n/a (diagnostic) | 4061 / 0 |
| tied-4096 | merge | diagnostic | none (baseline unreachable, no budget) | 2.8 | 12.4 | 4.467 | 9.7 | 1.00 |  | n/a (diagnostic) | 2826 / 0 |
| tied-4096 | sequential | diagnostic | none (baseline unreachable, no budget) | 103.4 | 223.1 | 2.157 | 119.7 | 1.00 |  | n/a (diagnostic) | 4061 / 0 |

## raw/runM  host factor 0.939
| dataset | builder | class | gate | A ms | B ms | B/A | delta ms | P(B slower) | budget ms | result | unreachable A / B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clustered-20000 | deterministic | diagnostic | ratio+delta | 982.6 | 1001.1 | 1.019 | 18.5 | 0.68 |  | pass (diagnostic) | 0 / 0 |
| clustered-20000 | lockBased | diagnostic | ratio | 1014.8 | 1024.7 | 1.010 | 9.9 | 0.68 |  | pass (diagnostic) | 0 / 0 |
| clustered-20000 | merge | diagnostic | ratio+delta | 28.6 | 29.3 | 1.023 | 0.7 | 0.60 |  | pass (diagnostic) | 0 / 0 |
| clustered-20000 | sequential | diagnostic | ratio | 4351.5 | 4372.0 | 1.005 | 20.5 | 0.44 |  | pass (diagnostic) | 0 / 0 |
| fashion-20000 | deterministic | realistic | ratio | 2007.7 | 4655.6 | 2.319 | 2647.9 | 0.60 |  | pass | 0 / 0 |
| fashion-20000 | lockBased | realistic | ratio | 1816.6 | 4345.9 | 2.392 | 2529.3 | 0.76 |  | pass | 0 / 0 |
| fashion-20000 | merge | realistic | ratio+delta | 91.5 | 127.5 | 1.394 | 36.0 | 0.76 |  | pass | 0 / 0 |
| fashion-20000 | sequential | realistic | ratio | 7168.2 | 15950.8 | 2.225 | 8782.7 | 0.72 |  | pass | 0 / 0 |
| glove-60000 | deterministic | realistic | ratio | 7159.7 | 7213.8 | 1.008 | 54.1 | 0.48 |  | pass | 0 / 0 |
| glove-60000 | lockBased | realistic | ratio | 6780.2 | 7109.8 | 1.049 | 329.7 | 0.60 |  | pass | 0 / 0 |
| glove-60000 | merge | realistic | ratio+delta | 137.7 | 152.8 | 1.109 | 15.1 | 0.76 |  | pass | 0 / 0 |
| glove-60000 | sequential | realistic | ratio | 32608.7 | 34031.8 | 1.044 | 1423.0 | 0.64 |  | pass | 0 / 0 |
| tied-4096 | deterministic | diagnostic | ratio+delta | 104.0 | 172.2 | 1.656 | 68.2 | 1.00 |  | FAIL (diagnostic) | 0 / 0 |
| tied-4096 | lockBased | diagnostic | ratio+delta | 139.6 | 238.2 | 1.706 | 98.6 | 1.00 |  | FAIL (diagnostic) | 0 / 0 |
| tied-4096 | merge | diagnostic | ratio+delta | 7.4 | 13.4 | 1.813 | 6.0 | 1.00 |  | pass (diagnostic) | 0 / 0 |
| tied-4096 | sequential | diagnostic | ratio+delta | 181.8 | 228.5 | 1.257 | 46.7 | 1.00 |  | FAIL (diagnostic) | 0 / 0 |

QUALIFIES

## summarize.py (the #282 table), Run P

| dataset | builder | forks A/B | A median ms [min, max] | B median ms [min, max] | B/A | P(B slower) | verdict | unreachable A / B |
|---|---|---|---|---|---|---|---|---|
| clustered-20000 | deterministic | 5/5 | 996.6 [898.8, 1001.0] | 982.9 [903.7, 1031.7] | 0.986 | 0.52 | ok | 3 / 0 |
| clustered-20000 | lockBased | 5/5 | 1009.5 [998.6, 1042.6] | 1009.7 [922.0, 1067.1] | 1.000 | 0.44 | ok | 11 / 0 |
| clustered-20000 | merge | 5/5 | 28.1 [24.8, 32.8] | 26.5 [24.6, 34.9] | 0.946 | 0.32 | ok | 13081 / 0 |
| clustered-20000 | sequential | 5/5 | 4450.3 [3989.8, 4803.5] | 4438.7 [3998.0, 4665.3] | 0.997 | 0.40 | ok | 3 / 0 |
| fashion-20000 | deterministic | 5/5 | 4870.7 [2064.6, 5070.9] | 4787.5 [1910.5, 5041.5] | 0.983 | 0.48 | ok | 49 / 0 |
| fashion-20000 | lockBased | 5/5 | 4410.5 [1883.6, 4699.8] | 4465.3 [1693.5, 4548.2] | 1.012 | 0.44 | ok | 60 / 0 |
| fashion-20000 | merge | 5/5 | 167.2 [89.6, 192.4] | 133.8 [77.5, 186.0] | 0.800 | 0.40 | ok | 67 / 0 |
| fashion-20000 | sequential | 5/5 | 15983.1 [6762.2, 18182.7] | 16101.9 [7085.0, 17195.0] | 1.007 | 0.56 | ok | 52 / 0 |
| glove-60000 | deterministic | 5/5 | 6793.9 [5949.5, 7734.8] | 7163.1 [6193.1, 7905.0] | 1.054 | 0.60 | ok | 0 / 0 |
| glove-60000 | lockBased | 5/5 | 6962.1 [6142.7, 7624.9] | 7236.5 [6228.3, 7851.9] | 1.039 | 0.68 | ok | 10 / 0 |
| glove-60000 | merge | 5/5 | 135.7 [113.5, 177.5] | 138.9 [102.0, 185.0] | 1.024 | 0.52 | ok | 0 / 0 |
| glove-60000 | sequential | 5/5 | 33336.3 [29645.6, 37592.5] | 34430.9 [28363.4, 38913.5] | 1.033 | 0.52 | ok | 0 / 0 |
| tied-4096 | deterministic | 5/5 | 74.9 [71.9, 78.2] | 168.2 [166.5, 177.9] | 2.247 | 1.00 | MATERIAL | 4046 / 0 |
| tied-4096 | lockBased | 5/5 | 107.3 [99.8, 111.7] | 249.3 [235.5, 262.2] | 2.323 | 1.00 | MATERIAL | 4061 / 0 |
| tied-4096 | merge | 5/5 | 2.8 [2.3, 4.1] | 12.4 [11.4, 13.6] | 4.467 | 1.00 | MATERIAL | 2826 / 0 |
| tied-4096 | sequential | 5/5 | 103.4 [94.5, 105.6] | 223.1 [204.5, 229.3] | 2.157 | 1.00 | MATERIAL | 4061 / 0 |

## summarize.py, Run M

| dataset | builder | forks A/B | A median ms [min, max] | B median ms [min, max] | B/A | P(B slower) | verdict | unreachable A / B |
|---|---|---|---|---|---|---|---|---|
| clustered-20000 | deterministic | 5/5 | 982.6 [888.9, 1041.2] | 1001.1 [982.9, 1040.3] | 1.019 | 0.68 | ok | 0 / 0 |
| clustered-20000 | lockBased | 5/5 | 1014.8 [932.1, 1053.8] | 1024.7 [1002.6, 1060.6] | 1.010 | 0.68 | ok | 0 / 0 |
| clustered-20000 | merge | 5/5 | 28.6 [23.2, 30.9] | 29.3 [24.8, 30.8] | 1.023 | 0.60 | ok | 0 / 0 |
| clustered-20000 | sequential | 5/5 | 4351.5 [3890.1, 4654.4] | 4372.0 [3926.3, 4610.9] | 1.005 | 0.44 | ok | 0 / 0 |
| fashion-20000 | deterministic | 5/5 | 2007.7 [1995.9, 4880.4] | 4655.6 [2231.9, 4693.6] | 2.319 | 0.60 | ok | 0 / 0 |
| fashion-20000 | lockBased | 5/5 | 1816.6 [1727.8, 4397.8] | 4345.9 [1958.4, 4517.8] | 2.392 | 0.76 | ok | 0 / 0 |
| fashion-20000 | merge | 5/5 | 91.5 [79.6, 137.2] | 127.5 [97.9, 138.4] | 1.394 | 0.76 | ok | 0 / 0 |
| fashion-20000 | sequential | 5/5 | 7168.2 [6665.1, 17011.5] | 15950.8 [7998.8, 17300.1] | 2.225 | 0.72 | ok | 0 / 0 |
| glove-60000 | deterministic | 5/5 | 7159.7 [6767.0, 7670.0] | 7213.8 [6692.2, 7631.5] | 1.008 | 0.48 | ok | 0 / 0 |
| glove-60000 | lockBased | 5/5 | 6780.2 [6694.8, 7526.0] | 7109.8 [6595.1, 7942.3] | 1.049 | 0.60 | ok | 0 / 0 |
| glove-60000 | merge | 5/5 | 137.7 [104.4, 158.2] | 152.8 [140.1, 165.0] | 1.109 | 0.76 | ok | 0 / 0 |
| glove-60000 | sequential | 5/5 | 32608.7 [28447.6, 34687.7] | 34031.8 [31559.1, 36759.0] | 1.044 | 0.64 | ok | 0 / 0 |
| tied-4096 | deterministic | 5/5 | 104.0 [96.7, 109.0] | 172.2 [153.9, 179.4] | 1.656 | 1.00 | MATERIAL | 0 / 0 |
| tied-4096 | lockBased | 5/5 | 139.6 [130.6, 156.8] | 238.2 [234.2, 254.3] | 1.706 | 1.00 | MATERIAL | 0 / 0 |
| tied-4096 | merge | 5/5 | 7.4 [4.3, 8.9] | 13.4 [11.4, 15.2] | 1.813 | 1.00 | MATERIAL | 0 / 0 |
| tied-4096 | sequential | 5/5 | 181.8 [164.7, 187.5] | 228.5 [208.7, 231.7] | 1.257 | 1.00 | MATERIAL | 0 / 0 |
