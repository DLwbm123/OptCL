# Online paired verifier comparison

64 fresh seeds per arm. Joint requires both the new task and weak direction to reach target on the same iterate; all three additionally requires retaining the strong direction on that iterate. Misses count as 1025 steps.

| Arm | Joint hits | All three | Mean capped steps | Steps / Adam | Train ms | Time / Adam | Numeric bytes / Adam | Peak CUDA MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adam | 64/64 | 0/64 | 672.52 | 1.000 | 1858.14 | 1.000 | 1.000 | 77.68 |
| marginal | 6/64 | 4/64 | 993.03 | 1.477 | 5095.85 | 2.742 | 1.082 | 83.65 |
| joint | 47/64 | 44/64 | 806.95 | 1.200 | 3563.24 | 1.918 | 1.082 | 83.65 |

## Matched seed outcomes

| Endpoint | Both | Newly passed with joint regression | Lost with joint regression | Neither | Two-sided exact McNemar p |
|---|---:|---:|---:|---:|---:|
| Joint target | 5 | 42 | 1 | 16 | 1e-11 |
| All three | 4 | 40 | 0 | 20 | 1.819e-12 |

## Old-phase window audit

Counts aggregate windows or admissions and are descriptive. Each arm follows its own trajectory after the first differing update. Oracle risks are logged only in separate deterministic replay.

| Arm | Scored windows | Energy OK and true window risk low | Of these rejected | Admitted | Average true risk high among admitted | Last pre-update risk high among admitted | Post-write risk high among admitted | Window mean low, post high | Last pre low, post high | Seeds with old-phase admission | Strong coverage at switch among seeds that acquired it |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| marginal | 512 | 79 | 73 | 9 | 3 | 3 | 2 | 0 | 0 | 9 | 5/43 |
| joint | 512 | 55 | 6 | 52 | 3 | 4 | 5 | 3 | 2 | 52 | 38/45 |

## First differing old-phase decision on an identical trajectory

Each seed contributes at most one window. Both arms had the same candidate and weights up to this decision. A post-update error above .0025 at this first divergence describes the response that would actually be saved.

| First difference | Seeds | True mean risk low | Post-update risk low |
|---|---:|---:|---:|
| joint admits / marginal rejects | 46 | 43 | 41 |
| marginal admits / joint rejects | 2 | 0 | 1 |

## Paired hardware splits

| GPU | Arm | All three | Time / same-card Adam |
|---|---|---:|---:|
| 6 | adam | 0/32 | 1.000 |
| 6 | marginal | 3/32 | 2.691 |
| 6 | joint | 21/32 | 1.816 |
| 7 | adam | 0/32 | 1.000 |
| 7 | marginal | 1/32 | 2.797 |
| 7 | joint | 23/32 | 2.026 |
