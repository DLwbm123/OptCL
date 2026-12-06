# Projected quadratic updates

Each scenario contains 256 paired streams. Cumulative loss sums the 32 post-event population losses. Negative paired differences favor the batch rule. Brackets give unadjusted 95% paired t intervals over streams.

| Geometry | Event | Protect | Old RMS | Direction | Batch | Batch minus protect | Batch minus direction |
|---|---|---:|---:|---:|---:|---|---|
| iso | static | 18.8453 | 18.8486 | 18.8453 | 18.8453 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| iso | variance | 19.6019 | 19.6703 | 19.6025 | 19.6024 | +0.0004 [-0.0002, +0.0010] | -0.0001 [-0.0003, +0.0001] |
| iso | reverse | 111.8928 | 111.0656 | 107.4003 | 106.9190 | -4.9739 [-5.0402, -4.9075] | -0.4813 [-0.5486, -0.4141] |
| iso | joint | 113.6251 | 112.4939 | 112.3947 | 112.4297 | -1.1954 [-1.3452, -1.0455] | +0.0351 [-0.0922, +0.1623] |
| rank1 | static | 22.6010 | 22.6187 | 25.0223 | 22.6010 | +0.0000 [+0.0000, +0.0000] | -2.4212 [-2.5918, -2.2507] |
| rank1 | variance | 22.9213 | 23.1594 | 30.1679 | 22.9752 | +0.0539 [+0.0034, +0.1044] | -7.1927 [-7.6493, -6.7360] |
| rank1 | reverse | 106.4800 | 106.2947 | 98.5047 | 105.8797 | -0.6002 [-0.7647, -0.4358] | +7.3751 [+7.1311, +7.6190] |
| rank1 | joint | 106.4521 | 105.6639 | 103.2094 | 106.3326 | -0.1195 [-0.2895, +0.0505] | +3.1232 [+2.1354, +4.1110] |

## Selection diagnostics

The event and early columns count streams with any alert in 32 and 6 steps. False direction counts streams with an alert when the population gradient has nonnegative alignment with the pre-update momentum. Better, worse, and missed count steps using the two feasible candidates evaluated at the same state. Gain sums the within-step advantages of selected fresh steps and divides by the number of streams. Old loss evaluates the initial task at the final state.

| Geometry | Event | Policy | Event | Early | False direction | Better | Worse | Missed | Gain | Old loss |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| iso | static | protect | 0 | 0 | 0 | 0 | 0 | 0 | 0.00000 | 0.47951 |
| iso | static | old_rms | 22 | 2 | 22 | 0 | 23 | 0 | -0.00046 | 0.47962 |
| iso | static | direction | 0 | 0 | 0 | 0 | 0 | 0 | 0.00000 | 0.47951 |
| iso | static | batch | 0 | 0 | 0 | 0 | 0 | 0 | 0.00000 | 0.47951 |
| iso | variance | protect | 0 | 0 | 0 | 0 | 0 | 1 | 0.00000 | 0.54395 |
| iso | variance | old_rms | 104 | 67 | 104 | 0 | 118 | 1 | -0.00848 | 0.54551 |
| iso | variance | direction | 3 | 0 | 3 | 0 | 3 | 1 | -0.00017 | 0.54397 |
| iso | variance | batch | 2 | 0 | 2 | 0 | 2 | 1 | -0.00013 | 0.54396 |
| iso | reverse | protect | 0 | 0 | 0 | 0 | 0 | 4088 | 0.00000 | 1.25265 |
| iso | reverse | old_rms | 155 | 155 | 0 | 155 | 0 | 3940 | 0.03214 | 1.26426 |
| iso | reverse | direction | 256 | 256 | 0 | 815 | 0 | 3195 | 0.17999 | 1.31484 |
| iso | reverse | batch | 256 | 256 | 0 | 928 | 0 | 3057 | 0.20155 | 1.32142 |
| iso | joint | protect | 0 | 0 | 0 | 0 | 0 | 3201 | 0.00000 | 1.19425 |
| iso | joint | old_rms | 151 | 150 | 1 | 153 | 1 | 3018 | 0.04614 | 1.21001 |
| iso | joint | direction | 130 | 130 | 0 | 145 | 0 | 3023 | 0.04973 | 1.21124 |
| iso | joint | batch | 133 | 133 | 0 | 140 | 0 | 3024 | 0.04842 | 1.21076 |
| rank1 | static | protect | 0 | 0 | 0 | 0 | 0 | 1310 | 0.00000 | 0.59435 |
| rank1 | static | old_rms | 8 | 1 | 8 | 0 | 8 | 1320 | -0.00090 | 0.59489 |
| rank1 | static | direction | 256 | 207 | 256 | 7 | 2224 | 2309 | -0.13956 | 0.70215 |
| rank1 | static | batch | 0 | 0 | 0 | 0 | 0 | 1310 | 0.00000 | 0.59435 |
| rank1 | variance | protect | 0 | 0 | 0 | 0 | 0 | 2024 | 0.00000 | 0.65188 |
| rank1 | variance | old_rms | 50 | 23 | 48 | 2 | 48 | 2110 | -0.01913 | 0.65957 |
| rank1 | variance | direction | 256 | 249 | 256 | 891 | 2907 | 2530 | -0.53720 | 0.98237 |
| rank1 | variance | batch | 19 | 1 | 10 | 9 | 10 | 2019 | -0.00313 | 0.65471 |
| rank1 | reverse | protect | 0 | 0 | 0 | 0 | 0 | 4327 | 0.00000 | 1.33617 |
| rank1 | reverse | old_rms | 24 | 19 | 6 | 19 | 6 | 4313 | 0.00522 | 1.33885 |
| rank1 | reverse | direction | 256 | 255 | 249 | 1037 | 826 | 3298 | 0.16934 | 1.44904 |
| rank1 | reverse | batch | 47 | 47 | 0 | 53 | 0 | 4275 | 0.02367 | 1.34601 |
| rank1 | joint | protect | 0 | 0 | 0 | 0 | 0 | 3528 | 0.00000 | 1.30922 |
| rank1 | joint | old_rms | 63 | 48 | 17 | 52 | 17 | 3473 | 0.02751 | 1.31962 |
| rank1 | joint | direction | 256 | 256 | 256 | 1275 | 2263 | 2770 | -0.44152 | 1.15084 |
| rank1 | joint | batch | 14 | 5 | 6 | 10 | 6 | 3512 | 0.00498 | 1.30992 |
