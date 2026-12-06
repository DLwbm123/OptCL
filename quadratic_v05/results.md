# Three-batch follow-up

Each cell uses 256 paired streams. Negative differences in cumulative 32-step population loss favor three batches. Intervals are marginal paired 95% t intervals.

| Geometry | Event | Protect | Old RMS | Single | Three | Three minus single | Three minus protect |
|---|---|---:|---:|---:|---:|---|---|
| iso | static | 18.8642 | 18.8674 | 18.8642 | 18.8642 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| iso | variance | 19.6145 | 19.6903 | 19.6147 | 19.6146 | -0.0001 [-0.0004, +0.0001] | +0.0001 [-0.0001, +0.0002] |
| iso | reverse | 111.9585 | 111.1584 | 106.9408 | 106.5623 | -0.3786 [-0.4407, -0.3164] | -5.3962 [-5.4267, -5.3657] |
| iso | joint | 113.6937 | 112.5702 | 112.6527 | 112.1142 | -0.5385 [-0.6910, -0.3859] | -1.5795 [-1.7738, -1.3851] |
| rank1 | static | 22.5606 | 22.5733 | 22.5606 | 22.5606 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| rank1 | variance | 23.2865 | 23.4262 | 23.2843 | 23.2865 | +0.0021 [-0.0332, +0.0374] | +0.0000 [+0.0000, +0.0000] |
| rank1 | reverse | 106.6352 | 106.3457 | 106.1425 | 105.9164 | -0.2260 [-0.3603, -0.0917] | -0.7187 [-0.8755, -0.5619] |
| rank1 | joint | 107.0495 | 106.2091 | 106.9361 | 107.0347 | +0.0987 [-0.0245, +0.2218] | -0.0147 [-0.0438, +0.0143] |

## Intervention diagnostics

Early counts streams with an alert in the first six steps. False counts streams with a false-direction alert in 32 steps. Gain is mean summed within-state advantage of selected fresh steps. Old loss is evaluated on the initial quadratic at the end.

| Geometry | Event | Policy | Early | False | Better steps | Worse steps | Missed steps | Gain | Old loss |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| iso | static | protect | 0 | 0 | 0 | 0 | 0 | 0.00000 | 0.48005 |
| iso | static | old_rms | 2 | 18 | 0 | 18 | 0 | -0.00036 | 0.48019 |
| iso | static | batch | 0 | 0 | 0 | 0 | 0 | 0.00000 | 0.48005 |
| iso | static | batch_three | 0 | 0 | 0 | 0 | 0 | 0.00000 | 0.48005 |
| iso | variance | protect | 0 | 0 | 0 | 0 | 6 | 0.00000 | 0.54389 |
| iso | variance | old_rms | 79 | 119 | 0 | 129 | 6 | -0.00924 | 0.54557 |
| iso | variance | batch | 0 | 2 | 0 | 2 | 6 | -0.00013 | 0.54397 |
| iso | variance | batch_three | 0 | 1 | 0 | 1 | 6 | -0.00007 | 0.54397 |
| iso | reverse | protect | 0 | 0 | 0 | 0 | 4070 | 0.00000 | 1.25176 |
| iso | reverse | old_rms | 150 | 0 | 150 | 0 | 3921 | 0.03117 | 1.26295 |
| iso | reverse | batch | 256 | 0 | 939 | 0 | 3051 | 0.20356 | 1.32104 |
| iso | reverse | batch_three | 256 | 7 | 1032 | 0 | 2936 | 0.22069 | 1.32618 |
| iso | joint | protect | 0 | 0 | 0 | 0 | 3205 | 0.00000 | 1.19347 |
| iso | joint | old_rms | 153 | 0 | 155 | 0 | 3014 | 0.04575 | 1.20907 |
| iso | joint | batch | 111 | 0 | 123 | 0 | 3046 | 0.04245 | 1.20784 |
| iso | joint | batch_three | 153 | 6 | 261 | 0 | 2874 | 0.06832 | 1.21549 |
| rank1 | static | protect | 0 | 0 | 0 | 0 | 1247 | 0.00000 | 0.58986 |
| rank1 | static | old_rms | 3 | 8 | 0 | 8 | 1251 | -0.00098 | 0.59046 |
| rank1 | static | batch | 0 | 0 | 0 | 0 | 1247 | 0.00000 | 0.58986 |
| rank1 | static | batch_three | 0 | 0 | 0 | 0 | 1247 | 0.00000 | 0.58986 |
| rank1 | variance | protect | 0 | 0 | 0 | 0 | 1984 | 0.00000 | 0.65356 |
| rank1 | variance | old_rms | 26 | 31 | 7 | 31 | 2027 | -0.00787 | 0.65611 |
| rank1 | variance | batch | 1 | 3 | 6 | 3 | 1970 | 0.00046 | 0.65348 |
| rank1 | variance | batch_three | 0 | 0 | 0 | 0 | 1984 | 0.00000 | 0.65356 |
| rank1 | reverse | protect | 0 | 0 | 0 | 0 | 4313 | 0.00000 | 1.33512 |
| rank1 | reverse | old_rms | 29 | 5 | 29 | 5 | 4292 | 0.00952 | 1.33971 |
| rank1 | reverse | batch | 41 | 1 | 45 | 1 | 4262 | 0.01906 | 1.34345 |
| rank1 | reverse | batch_three | 75 | 0 | 96 | 0 | 4211 | 0.02828 | 1.34733 |
| rank1 | joint | protect | 0 | 0 | 0 | 0 | 3573 | 0.00000 | 1.29275 |
| rank1 | joint | old_rms | 42 | 19 | 50 | 19 | 3510 | 0.02614 | 1.30119 |
| rank1 | joint | batch | 5 | 3 | 7 | 3 | 3556 | 0.00426 | 1.29416 |
| rank1 | joint | batch_three | 0 | 0 | 0 | 0 | 3573 | 0.00000 | 1.29300 |
