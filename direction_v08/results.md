# Online direction-estimation results

Each cell uses 256 paired streams. Matched old loss is measured at the first crossing of new excess loss 0.10. The reach and revisit columns are mean numbers of updates, with misses capped at 97 and 33. The axis column measures squared alignment with the old direction that interferes with the new task, before switching. The final column counts how often the learned policy applied its projection during the new stage, summed across seeds.

| Scenario | Track | Policy | Switch old loss | Matched old loss | Coverage | Reach | Revisit | Axis | Projections |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| rank1 | fork | momentum | 0.000001 | 0.038185 | 256 | 15.73 | 33.00 | — | — |
| rank1 | fork | adam | 0.000001 | 0.019668 | 256 | 2.09 | 4.22 | — | — |
| rank1 | fork | selective | 0.000001 | 0.000001 | 256 | 25.45 | 0.00 | 1.0000 | 24576 |
| rank1 | fork | rotating | 0.000001 | 0.002513 | 256 | 27.92 | 33.00 | 1.0000 | 5632 |
| rank1 | fork | oracle | 0.000001 | 0.000001 | 256 | 25.45 | 0.00 | — | — |
| rank1 | online | momentum | 0.000001 | 0.038185 | 256 | 15.73 | 33.00 | — | — |
| rank1 | online | adam | 0.000042 | 0.025377 | 256 | 2.02 | 3.70 | — | — |
| rank1 | online | selective | 0.000001 | 0.000001 | 256 | 25.45 | 0.00 | 1.0000 | 24576 |
| rank1 | online | rotating | 0.000001 | 0.002513 | 256 | 27.92 | 33.00 | 1.0000 | 5632 |
| rank1 | online | oracle | 0.000001 | 0.000001 | 256 | 25.45 | 0.00 | — | — |
| rank2_on | fork | momentum | 0.000001 | 0.038186 | 256 | 15.73 | 33.00 | — | — |
| rank2_on | fork | adam | 0.000001 | 0.020785 | 256 | 2.14 | 4.57 | — | — |
| rank2_on | fork | selective | 0.000001 | 0.001461 | 256 | 25.26 | 4.71 | 0.9898 | 24576 |
| rank2_on | fork | rotating | 0.000001 | 0.006614 | 256 | 28.59 | 33.00 | 0.9582 | 5878 |
| rank2_on | fork | oracle | 0.000001 | 0.000001 | 256 | 25.45 | 0.00 | — | — |
| rank2_on | online | momentum | 0.000001 | 0.038186 | 256 | 15.73 | 33.00 | — | — |
| rank2_on | online | adam | 0.000146 | 0.026197 | 256 | 2.03 | 4.63 | — | — |
| rank2_on | online | selective | 0.000006 | 0.002198 | 256 | 25.21 | 6.32 | 0.9841 | 24576 |
| rank2_on | online | rotating | 0.000005 | 0.011084 | 256 | 29.14 | 33.00 | 0.9207 | 6098 |
| rank2_on | online | oracle | 0.000001 | 0.000001 | 256 | 25.45 | 0.00 | — | — |
| rank2_off | fork | momentum | 0.000001 | 0.038198 | 256 | 15.74 | 33.00 | — | — |
| rank2_off | fork | adam | 0.000001 | 0.036587 | 256 | 2.02 | 4.10 | — | — |
| rank2_off | fork | selective | 0.000001 | 0.038195 | 256 | 15.80 | 33.00 | 0.0102 | 24576 |
| rank2_off | fork | rotating | 0.000001 | 0.039733 | 256 | 16.41 | 33.00 | 0.0418 | 18425 |
| rank2_off | fork | oracle | 0.000001 | 0.000001 | 256 | 25.45 | 0.00 | — | — |
| rank2_off | online | momentum | 0.000001 | 0.038198 | 256 | 15.74 | 33.00 | — | — |
| rank2_off | online | adam | 0.000146 | 0.037282 | 256 | 2.01 | 3.88 | — | — |
| rank2_off | online | selective | 0.000006 | 0.038189 | 256 | 15.81 | 33.00 | 0.0159 | 24576 |
| rank2_off | online | rotating | 0.000005 | 0.041570 | 256 | 17.25 | 33.00 | 0.0793 | 16461 |
| rank2_off | online | oracle | 0.000001 | 0.000001 | 256 | 25.45 | 0.00 | — | — |

## Paired differences in matched old loss

Negative favors the selective estimator. Intervals are marginal 95% paired t intervals on seeds that reached the target under both policies. Interpret cells below 95% joint coverage as descriptive.

| Scenario | Track | Selective minus momentum (n) | Selective minus Adam (n) |
|---|---|---|---|
| rank1 | fork | -0.03818 [-0.03821, -0.03816] (256) | -0.01967 [-0.02003, -0.01931] (256) |
| rank1 | online | -0.03818 [-0.03821, -0.03816] (256) | -0.02538 [-0.02648, -0.02427] (256) |
| rank2_on | fork | -0.03672 [-0.03700, -0.03645] (256) | -0.01932 [-0.01979, -0.01886] (256) |
| rank2_on | online | -0.03599 [-0.03641, -0.03556] (256) | -0.02400 [-0.02512, -0.02288] (256) |
| rank2_off | fork | -0.00000 [-0.00001, +0.00000] (256) | +0.00161 [+0.00103, +0.00219] (256) |
| rank2_off | online | -0.00001 [-0.00002, +0.00000] (256) | +0.00091 [-0.00060, +0.00242] (256) |
