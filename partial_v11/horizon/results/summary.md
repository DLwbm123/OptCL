# Independent longer-horizon results

B-phase budget 1024; misses take 1025 steps. All means include every seed.

| Arm | Joint hits /64 | All three /64 | Strong loss at joint or cap | Capped steps | Steps / Adam | Time / Adam | Numeric bytes / Adam | Final weak loss | Final new loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adam | 64 | 0 | 0.56447 | 670.64 | 1.000 | 1.000 | 1.000 | 0.00015172 | 0.00016501 |
| whole | 0 | 0 | 1.6185 | 1025.00 | 1.528 | 3.171 | 1.042 | 0.015293 | 7.5566e-05 |
| raw | 0 | 0 | 10.128 | 1025.00 | 1.528 | 1.840 | 1.082 | 0.19259 | 0.0015653 |
| white | 10 | 4 | 3.2433 | 974.31 | 1.453 | 2.654 | 1.082 | 0.0054615 | 0.001743 |
| oracle | 64 | 60 | 0.0019706 | 691.94 | 1.032 | 1.049 | 1.036 | 0.0024668 | 8.1848e-05 |
