# Joint-target results

Misses count as 513 updates. Retention is checked at each method’s own first jointly qualifying update.

| Case | Arm | N | Partial at switch | Joint hits | All three | Strong loss at joint or cap | Mean capped steps | Step ratio | Time ratio | Numeric state ratio | Peak CUDA MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| main | adam | 64 | 45 | 0 | 0 | 0.53322 | 513.00 | 1.000 | 1.000 | 1.000 | 40.49 |
| main | whole | 64 | 45 | 0 | 0 | 0.55162 | 513.00 | 1.000 | 3.164 | 1.042 | 46.45 |
| main | raw | 64 | 42 | 0 | 0 | 2.5426 | 513.00 | 1.000 | 1.467 | 1.082 | 46.46 |
| main | white | 64 | 46 | 0 | 0 | 1.3615 | 513.00 | 1.000 | 2.472 | 1.082 | 46.46 |
| main | oracle | 64 | 61 | 0 | 0 | 0.0019909 | 513.00 | 1.000 | 1.054 | 1.018 | 40.49 |
| coordinate | adam | 8 | 0 | 0 | 0 | 0.48662 | 513.00 | 1.000 | 1.000 | 1.000 | 40.49 |
| coordinate | whole | 8 | 0 | 0 | 0 | 0.48662 | 513.00 | 1.000 | 1.423 | 1.021 | 46.44 |
| coordinate | raw | 8 | 0 | 0 | 0 | 0.55914 | 513.00 | 1.000 | 1.809 | 1.082 | 46.46 |
| coordinate | white | 8 | 0 | 0 | 0 | 0.59309 | 513.00 | 1.000 | 2.473 | 1.082 | 46.46 |
| coordinate | oracle | 8 | 0 | 0 | 0 | 0.48662 | 513.00 | 1.000 | 1.036 | 1.000 | 40.49 |
| zero | adam | 8 | 0 | 8 | 0 | 0.616 | 21.62 | 1.000 | 1.000 | 1.000 | 40.49 |
| zero | whole | 8 | 0 | 8 | 0 | 0.616 | 21.62 | 1.000 | 3.237 | 1.042 | 46.45 |
| zero | raw | 8 | 0 | 8 | 8 | 0.00034037 | 26.12 | 1.208 | 1.346 | 1.082 | 46.46 |
| zero | white | 8 | 0 | 8 | 8 | 0.00026284 | 25.25 | 1.168 | 1.441 | 1.082 | 46.46 |
| zero | oracle | 8 | 0 | 8 | 0 | 0.0073113 | 33.88 | 1.566 | 1.101 | 1.036 | 40.49 |
| short_fit | adam | 8 | 3 | 0 | 0 | 0.58251 | 513.00 | 1.000 | 1.000 | 1.000 | 39.74 |
| short_fit | whole | 8 | 3 | 0 | 0 | 0.59164 | 513.00 | 1.000 | 3.012 | 1.042 | 45.70 |
| short_fit | raw | 8 | 3 | 0 | 0 | 1.2537 | 513.00 | 1.000 | 1.321 | 1.082 | 45.71 |
| short_fit | white | 8 | 3 | 0 | 0 | 1.3073 | 513.00 | 1.000 | 2.654 | 1.082 | 45.71 |
| short_fit | oracle | 8 | 2 | 0 | 0 | 0.0051744 | 513.00 | 1.000 | 1.002 | 1.018 | 39.74 |
| offset | adam | 8 | 6 | 0 | 0 | 0.53608 | 513.00 | 1.000 | 1.000 | 1.000 | 41.15 |
| offset | whole | 8 | 6 | 0 | 0 | 0.54864 | 513.00 | 1.000 | 3.250 | 1.042 | 47.11 |
| offset | raw | 8 | 2 | 0 | 0 | 2.9237 | 513.00 | 1.000 | 1.332 | 1.082 | 47.12 |
| offset | white | 8 | 8 | 0 | 0 | 0.78252 | 513.00 | 1.000 | 2.206 | 1.082 | 47.12 |
| offset | oracle | 8 | 8 | 0 | 0 | 0.0020132 | 513.00 | 1.000 | 1.106 | 1.018 | 41.15 |

## Admissions before interference

Coverage is squared projection onto the protected span. The 0.90 coverage cutoff below is descriptive. False admissions count old-phase directions with a measured population error above .0025; off-span directions without an identifiable old response are excluded from that denominator.

| Case | Arm | Eligible strong directions covered / acquired | Mean u coverage | Mean w coverage | False / scored admissions | Median first old-phase admission |
|---|---|---:|---:|---:|---:|---:|
| main | adam | 0/45 | 0.000 | 0.000 | 0/0 | — |
| main | whole | 0/45 | 0.000 | 0.000 | 0/0 | — |
| main | raw | 5/42 | 0.182 | 0.568 | 48/48 | 72.0 |
| main | white | 4/46 | 0.078 | 0.000 | 3/5 | 60 |
| main | oracle | 61/61 | 1.000 | 0.000 | 5/64 | 48.0 |
| coordinate | adam | 0/0 | 0.000 | 0.000 | 0/0 | — |
| coordinate | whole | 0/0 | 0.000 | 0.000 | 0/0 | — |
| coordinate | raw | 0/0 | 0.000 | 0.000 | 0/0 | — |
| coordinate | white | 0/0 | 0.000 | 0.000 | 0/0 | — |
| coordinate | oracle | 0/0 | 0.000 | 0.000 | 0/0 | — |
| zero | adam | 0/8 | 0.000 | 0.000 | 0/0 | — |
| zero | whole | 0/8 | 0.000 | 0.000 | 0/0 | — |
| zero | raw | 8/8 | 1.000 | 1.000 | 0/16 | 12.0 |
| zero | white | 8/8 | 1.000 | 1.000 | 0/16 | 12.0 |
| zero | oracle | 0/0 | 1.000 | 1.000 | 8/16 | 1.0 |
| short_fit | adam | 0/3 | 0.000 | 0.000 | 0/0 | — |
| short_fit | whole | 0/3 | 0.000 | 0.000 | 0/0 | — |
| short_fit | raw | 0/3 | 0.000 | 0.000 | 0/0 | — |
| short_fit | white | 0/3 | 0.000 | 0.000 | 0/0 | — |
| short_fit | oracle | 2/2 | 1.000 | 0.000 | 6/8 | 1.0 |
| offset | adam | 0/6 | 0.000 | 0.000 | 0/0 | — |
| offset | whole | 0/6 | 0.000 | 0.000 | 0/0 | — |
| offset | raw | 0/2 | 0.166 | 0.584 | 6/6 | 54.0 |
| offset | white | 3/8 | 0.375 | 0.000 | 3/3 | 96 |
| offset | oracle | 8/8 | 1.000 | 0.000 | 0/8 | 52.5 |

## Timing by physical GPU on the main stream

Each time ratio uses the same seeds and physical GPU as its Adam reference. Each method runs through its own joint target or the common cap.

| Arm | GPU 6 mean ms | Ratio | GPU 7 mean ms | Ratio |
|---|---:|---:|---:|---:|
| adam | 1437.41 | 1.000 | 1378.42 | 1.000 |
| whole | 4740.77 | 3.298 | 4169.30 | 3.025 |
| raw | 2109.24 | 1.467 | 2022.17 | 1.467 |
| white | 3568.66 | 2.483 | 3393.03 | 2.462 |
| oracle | 1486.67 | 1.034 | 1481.47 | 1.075 |

Residual reuse time / duplicate-forward time, median of seven paired round ratios: 1.0851.
