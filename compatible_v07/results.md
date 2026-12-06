# Compatible-task results

Each policy continued from the same learned checkpoint in each of 256 independent rotations and sample streams. Lower old loss indicates better preservation at equal new progress. The delta column is paired against standard momentum at the primary new loss of 0.10, with a marginal 95% t interval. Each threshold column gives mean old loss and coverage. The budget column is the mean best new loss before first exceeding 0.02 old loss. Revisit counts updates to reach 0.005 old loss, with unsuccessful runs counted as 33.

| Policy | Old at new 0.25 (n) | Old at new 0.10 (n) | Old at new 0.025 (n) | Delta at 0.10 [95% CI] | Budget new | Revisit / misses | Alerts on new task |
|---|---:|---:|---:|---|---:|---:|---:|
| momentum_half | 0.010728 (256) | 0.038207 (256) | 0.075363 (256) | -0.000010 [-0.000014, -0.000006] | 0.18878 | 33.00 / 256 | 0 |
| momentum | 0.010731 (256) | 0.038216 (256) | 0.075379 (256) | +0.000000 [+0.000000, +0.000000] | 0.19483 | 33.00 / 256 | 0 |
| momentum_double | 0.010737 (256) | 0.038230 (256) | 0.075403 (256) | +0.000014 [+0.000008, +0.000020] | 0.20324 | 21.71 / 0 | 0 |
| adam | 0.005193 (256) | 0.019282 (256) | 0.038738 (256) | -0.018934 [-0.019294, -0.018574] | 0.21759 | 4.43 / 0 | 0 |
| protect | 0.010731 (256) | 0.038215 (256) | 0.075374 (256) | -0.000001 [-0.000002, -0.000001] | 0.19331 | 33.00 / 256 | 0 |
| three_full | 0.010732 (256) | 0.038216 (256) | 0.075376 (256) | -0.000000 [-0.000001, +0.000000] | 0.19327 | 33.00 / 256 | 36 |
| three_half | 0.010732 (256) | 0.038216 (256) | 0.075375 (256) | -0.000001 [-0.000001, -0.000000] | 0.19322 | 33.00 / 256 | 36 |
| oracle_null | 0.000001 (256) | 0.000001 (256) | 0.000001 (256) | -0.038216 [-0.038238, -0.038193] | 0.00000 | 0.00 / 0 | 0 |

Mean old excess loss at the fork was 0.0000007. The oracle has access to the true old axis. Adam inherited the shared checkpoint and shadow moments. Coverage is conditional on reaching a target in 96 updates. These are regression losses.
