# v0.9: separating capacity, observations, and the update controller

Frozen evaluation: 256 paired seeds, starting at 79000. Base: `56848308014a813034c0f70f0b44744f94fd6707`. CPU diagnostic wall time: 133.68 s. See [protocol](../protocol.md) for the pre-evaluation design and [metadata](metadata.json) for versions and hashes.

**Scope:** shadow estimators see one common momentum training trajectory. Learned representations are frozen at a known boundary; recovery also uses that boundary. These are identification/controller diagnostics, not evidence of an autonomous continual optimizer. `exact_fit` starts at the old optimum with zero noise, separately from the from-zero iid/balanced conditions. Adam with a rank-two parameter-space basis is deliberately over budget (four parameter-sized vectors).

## 1. What the old observations identify

Coverage is squared projection onto the learned span; 1 means fully represented and 0 means invisible. Retained eigenvalues are unnormalized sums of batch-average observed second moments. For rank-one sketches, repeated truncation need not equal a full offline covariance eigendecomposition. Empty ranks are never filled with random vectors.

| Condition | Representation | Mean realized rank | Coverage u | Coverage w | Coverage free v | Eigenvalue 1 | Eigenvalue 2 | Switch old loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| iid | batch_gradient_r1 | 1.00 | 0.999560 | 0.000440 | 8.158e-33 | 11.4893 | 0 | 0.00000182 |
| iid | batch_gradient_r2 | 2.00 | 1.000000 | 1.000000 | 7.427e-31 | 11.4907 | 0.360293 | 0.00000182 |
| iid | sample_gradient_r1 | 1.00 | 0.993770 | 0.006230 | 9.028e-33 | 32.9023 | 0 | 0.00000182 |
| iid | sample_gradient_r2 | 2.00 | 1.000000 | 1.000000 | 2.421e-32 | 33.0613 | 11.1598 | 0.00000182 |
| iid | features_r1 | 1.00 | 0.459755 | 0.540245 | 8.018e-33 | 192.356 | 0 | 0.00000182 |
| iid | features_r2 | 2.00 | 1.000000 | 1.000000 | 2.522e-32 | 194.854 | 188.978 | 0.00000182 |
| iid | v08_shadow | 1.00 | 0.989025 | 0.010975 | 2.463e-33 | 0 | 0 | 0.00000182 |
| iid | oracle | 2.00 | 1.000000 | 1.000000 | 3.736e-33 | 0 | 0 | 0.00000182 |
| iid | empty | 0.00 | 0.000000 | 0.000000 | 0.000e+00 | 0 | 0 | 0.00000182 |
| balanced | batch_gradient_r1 | 1.00 | 1.000000 | 0.000000 | 1.974e-33 | 12.4026 | 0 | 0.00000159 |
| balanced | batch_gradient_r2 | 1.00 | 1.000000 | 0.000000 | 1.974e-33 | 12.4026 | 0 | 0.00000159 |
| balanced | sample_gradient_r1 | 1.00 | 0.980469 | 0.019531 | 2.286e-33 | 33.1768 | 0 | 0.00000159 |
| balanced | sample_gradient_r2 | 2.00 | 1.000000 | 1.000000 | 4.161e-33 | 33.6314 | 11.2505 | 0.00000159 |
| balanced | features_r1 | 1.00 | 0.503906 | 0.496094 | 2.313e-33 | 192.541 | 0 | 0.00000159 |
| balanced | features_r2 | 2.00 | 1.000000 | 1.000000 | 3.908e-33 | 195.067 | 189.268 | 0.00000159 |
| balanced | v08_shadow | 1.00 | 1.000000 | 0.000000 | 2.062e-33 | 0 | 0 | 0.00000159 |
| balanced | oracle | 2.00 | 1.000000 | 1.000000 | 3.736e-33 | 0 | 0 | 0.00000159 |
| balanced | empty | 0.00 | 0.000000 | 0.000000 | 0.000e+00 | 0 | 0 | 0.00000159 |
| exact_fit | batch_gradient_r1 | 0.00 | 0.000000 | 0.000000 | 0.000e+00 | 0 | 0 | 0.00000000 |
| exact_fit | batch_gradient_r2 | 0.00 | 0.000000 | 0.000000 | 0.000e+00 | 0 | 0 | 0.00000000 |
| exact_fit | sample_gradient_r1 | 0.00 | 0.000000 | 0.000000 | 0.000e+00 | 0 | 0 | 0.00000000 |
| exact_fit | sample_gradient_r2 | 0.00 | 0.000000 | 0.000000 | 0.000e+00 | 0 | 0 | 0.00000000 |
| exact_fit | features_r1 | 1.00 | 0.459755 | 0.540245 | 8.018e-33 | 192.356 | 0 | 0.00000000 |
| exact_fit | features_r2 | 2.00 | 1.000000 | 1.000000 | 2.522e-32 | 194.854 | 188.978 | 0.00000000 |
| exact_fit | v08_shadow | 0.00 | 0.000000 | 0.000000 | 0.000e+00 | 0 | 0 | 0.00000000 |
| exact_fit | oracle | 2.00 | 1.000000 | 1.000000 | 3.736e-33 | 0 | 0 | 0.00000000 |
| exact_fit | empty | 0.00 | 0.000000 | 0.000000 | 0.000e+00 | 0 | 0 | 0.00000000 |

The iid experiment exposes the second direction in finite-batch gradients. Balanced batches remove that component from the aggregate gradient but preserve it in individual gradients. At exact fit, both loss-gradient sources vanish while the squared-loss feature Hessian remains informative. This experiment establishes these statements only for the specified linear models.

## 2. Interference on the second old direction

`Segment old` is evaluated at the first interpolated parameter-segment crossing of new loss 0.10. `Segment steps` counts completed updates containing that crossing; `Fractional steps` additionally interpolates its position. These interpolated points are not executed optimizer states. `Discrete old/steps` refer to the first actual iterate with new loss <=0.10. Coverage columns count attained seeds; reach misses are capped at 97. Revisit uses plain base-controller updates on the old task, with misses capped at 33.

| Condition | Controller | Representation | Segment old | Segment steps | Fractional steps | Segment coverage | Discrete old | Discrete steps | Discrete coverage | Revisit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| iid | momentum | batch_gradient_r2 | 0.00000182 | 25.50 | 24.99 | 256/256 | 0.00000182 | 25.50 | 256/256 | 0.00 |
| iid | momentum | sample_gradient_r2 | 0.00000182 | 25.50 | 24.99 | 256/256 | 0.00000182 | 25.50 | 256/256 | 0.00 |
| iid | momentum | features_r2 | 0.00000182 | 25.50 | 24.99 | 256/256 | 0.00000182 | 25.50 | 256/256 | 0.00 |
| iid | momentum | v08_shadow | 0.03819565 | 15.81 | 15.36 | 256/256 | 0.04111468 | 15.81 | 256/256 | 33.00 |
| iid | momentum | oracle | 0.00000182 | 25.50 | 24.99 | 256/256 | 0.00000182 | 25.50 | 256/256 | 0.00 |
| iid | momentum | empty | 0.03820040 | 15.79 | 15.30 | 256/256 | 0.04131991 | 15.79 | 256/256 | 33.00 |
| iid | adam_metric | batch_gradient_r2 | 0.00000182 | 3.00 | 2.47 | 256/256 | 0.00000182 | 3.00 | 256/256 | 0.00 |
| iid | adam_metric | sample_gradient_r2 | 0.00000182 | 3.00 | 2.47 | 256/256 | 0.00000182 | 3.00 | 256/256 | 0.00 |
| iid | adam_metric | features_r2 | 0.00000182 | 3.00 | 2.47 | 256/256 | 0.00000182 | 3.00 | 256/256 | 0.00 |
| iid | adam_metric | v08_shadow | 0.03559003 | 2.04 | 1.71 | 256/256 | 0.05583362 | 2.04 | 256/256 | 4.04 |
| iid | adam_metric | oracle | 0.00000182 | 3.00 | 2.47 | 256/256 | 0.00000182 | 3.00 | 256/256 | 0.00 |
| iid | adam_metric | empty | 0.03607749 | 2.04 | 1.70 | 256/256 | 0.05695702 | 2.04 | 256/256 | 4.05 |
| balanced | momentum | batch_gradient_r2 | 0.03819819 | 15.79 | 15.30 | 256/256 | 0.04131984 | 15.79 | 256/256 | 33.00 |
| balanced | momentum | sample_gradient_r2 | 0.00000159 | 25.50 | 24.99 | 256/256 | 0.00000159 | 25.50 | 256/256 | 0.00 |
| balanced | momentum | features_r2 | 0.00000159 | 25.50 | 24.99 | 256/256 | 0.00000159 | 25.50 | 256/256 | 0.00 |
| balanced | momentum | v08_shadow | 0.03819819 | 15.79 | 15.30 | 256/256 | 0.04131984 | 15.79 | 256/256 | 33.00 |
| balanced | momentum | oracle | 0.00000159 | 25.50 | 24.99 | 256/256 | 0.00000159 | 25.50 | 256/256 | 0.00 |
| balanced | momentum | empty | 0.03819850 | 15.79 | 15.30 | 256/256 | 0.04132016 | 15.79 | 256/256 | 33.00 |
| balanced | adam_metric | batch_gradient_r2 | 0.03808264 | 2.02 | 1.68 | 256/256 | 0.06049515 | 2.02 | 256/256 | 4.09 |
| balanced | adam_metric | sample_gradient_r2 | 0.00000159 | 2.98 | 2.40 | 256/256 | 0.00000159 | 2.98 | 256/256 | 0.00 |
| balanced | adam_metric | features_r2 | 0.00000159 | 2.98 | 2.40 | 256/256 | 0.00000159 | 2.98 | 256/256 | 0.00 |
| balanced | adam_metric | v08_shadow | 0.03808264 | 2.02 | 1.68 | 256/256 | 0.06049515 | 2.02 | 256/256 | 4.09 |
| balanced | adam_metric | oracle | 0.00000159 | 2.98 | 2.40 | 256/256 | 0.00000159 | 2.98 | 256/256 | 0.00 |
| balanced | adam_metric | empty | 0.03815200 | 2.02 | 1.68 | 256/256 | 0.06076558 | 2.02 | 256/256 | 4.05 |
| exact_fit | momentum | batch_gradient_r2 | 0.03819660 | 15.79 | 15.30 | 256/256 | 0.04131825 | 15.79 | 256/256 | 33.00 |
| exact_fit | momentum | sample_gradient_r2 | 0.03819660 | 15.79 | 15.30 | 256/256 | 0.04131825 | 15.79 | 256/256 | 33.00 |
| exact_fit | momentum | features_r2 | 0.00000000 | 25.50 | 24.99 | 256/256 | 0.00000000 | 25.50 | 256/256 | 0.00 |
| exact_fit | momentum | v08_shadow | 0.03819660 | 15.79 | 15.30 | 256/256 | 0.04131825 | 15.79 | 256/256 | 33.00 |
| exact_fit | momentum | oracle | 0.00000000 | 25.50 | 24.99 | 256/256 | 0.00000000 | 25.50 | 256/256 | 0.00 |
| exact_fit | momentum | empty | 0.03819660 | 15.79 | 15.30 | 256/256 | 0.04131825 | 15.79 | 256/256 | 33.00 |
| exact_fit | adam_metric | batch_gradient_r2 | 0.03920143 | 2.00 | 1.12 | 256/256 | 0.15117515 | 2.00 | 256/256 | 5.64 |
| exact_fit | adam_metric | sample_gradient_r2 | 0.03920143 | 2.00 | 1.12 | 256/256 | 0.15117515 | 2.00 | 256/256 | 5.64 |
| exact_fit | adam_metric | features_r2 | 0.00000000 | 2.00 | 1.31 | 256/256 | 0.00000000 | 2.00 | 256/256 | 0.00 |
| exact_fit | adam_metric | v08_shadow | 0.03920143 | 2.00 | 1.12 | 256/256 | 0.15117515 | 2.00 | 256/256 | 5.64 |
| exact_fit | adam_metric | oracle | 0.00000000 | 2.00 | 1.31 | 256/256 | 0.00000000 | 2.00 | 256/256 | 0.00 |
| exact_fit | adam_metric | empty | 0.03920143 | 2.00 | 1.12 | 256/256 | 0.15117515 | 2.00 | 256/256 | 5.64 |

## 3. Capacity contrasts at a fixed observation source

Marginal paired 95% t intervals; negative old-loss differences favor rank two. These comparisons use identical checkpoints, controllers, innovations, and observation sources. The sketch's admission/truncation rule is shared across capacities. They do not compare v0.8's selective admission rule to an otherwise identical rank-two gate.

| Condition | Controller | Interference | Observation | Rank2 minus rank1: segment old | Rank2 minus rank1: discrete reach |
|---|---|---|---|---|---|
| iid | momentum | on | batch_gradient | -0.000068 [-0.000079, -0.000057] (256) | +0.011719 [-0.001553, +0.024990] (256) |
| iid | momentum | on | sample_gradient | -0.000914 [-0.001075, -0.000753] (256) | +0.097656 [+0.061048, +0.134265] (256) |
| iid | momentum | on | features | -0.028759 [-0.030283, -0.027234] (256) | +6.031250 [+5.629432, +6.433068] (256) |
| iid | adam_metric | on | batch_gradient | -0.000629 [-0.000766, -0.000492] (256) | +0.003906 [-0.003786, +0.011599] (256) |
| iid | adam_metric | on | sample_gradient | -0.001591 [-0.001882, -0.001299] (256) | +0.003906 [-0.003786, +0.011599] (256) |
| iid | adam_metric | on | features | -0.019163 [-0.020076, -0.018250] (256) | +0.507812 [+0.445202, +0.570423] (256) |
| iid | momentum | off | batch_gradient | -0.038198 [-0.038225, -0.038172] (256) | +9.714844 [+9.637696, +9.791991] (256) |
| iid | momentum | off | sample_gradient | -0.038195 [-0.038221, -0.038168] (256) | +9.691406 [+9.612569, +9.770244] (256) |
| iid | momentum | off | features | -0.026247 [-0.027845, -0.024649] (256) | +5.304688 [+4.893771, +5.715604] (256) |
| iid | adam_metric | off | batch_gradient | -0.036014 [-0.036564, -0.035463] (256) | +0.964844 [+0.942131, +0.987557] (256) |
| iid | adam_metric | off | sample_gradient | -0.035814 [-0.036365, -0.035263] (256) | +0.964844 [+0.942131, +0.987557] (256) |
| iid | adam_metric | off | features | -0.017404 [-0.018977, -0.015831] (256) | +0.347656 [+0.288927, +0.406386] (256) |
| balanced | momentum | on | batch_gradient | +0.000000 [+0.000000, +0.000000] (256) | +0.000000 [+0.000000, +0.000000] (256) |
| balanced | momentum | on | sample_gradient | -0.000747 [-0.001400, -0.000094] (256) | +0.183594 [+0.022953, +0.344234] (256) |
| balanced | momentum | on | features | -0.018924 [-0.021277, -0.016572] (256) | +4.781250 [+4.184825, +5.377675] (256) |
| balanced | adam_metric | on | batch_gradient | +0.000000 [+0.000000, +0.000000] (256) | +0.000000 [+0.000000, +0.000000] (256) |
| balanced | adam_metric | on | sample_gradient | -0.001274 [-0.001613, -0.000935] (256) | +0.015625 [+0.000331, +0.030919] (256) |
| balanced | adam_metric | on | features | -0.010388 [-0.011586, -0.009189] (256) | +0.441406 [+0.380170, +0.502643] (256) |
| balanced | momentum | off | batch_gradient | +0.000000 [+0.000000, +0.000000] (256) | +0.000000 [+0.000000, +0.000000] (256) |
| balanced | momentum | off | sample_gradient | -0.037451 [-0.038102, -0.036799] (256) | +9.535156 [+9.351512, +9.718800] (256) |
| balanced | momentum | off | features | -0.019248 [-0.021603, -0.016892] (256) | +4.929688 [+4.323531, +5.535844] (256) |
| balanced | adam_metric | off | batch_gradient | +0.000000 [+0.000000, +0.000000] (256) | +0.000000 [+0.000000, +0.000000] (256) |
| balanced | adam_metric | off | sample_gradient | -0.037362 [-0.038305, -0.036420] (256) | +0.937500 [+0.907648, +0.967352] (256) |
| balanced | adam_metric | off | features | -0.019248 [-0.021646, -0.016850] (256) | +0.472656 [+0.411087, +0.534225] (256) |
| exact_fit | momentum | on | batch_gradient | +0.000000 [+0.000000, +0.000000] (256) | +0.000000 [+0.000000, +0.000000] (256) |
| exact_fit | momentum | on | sample_gradient | +0.000000 [+0.000000, +0.000000] (256) | +0.000000 [+0.000000, +0.000000] (256) |
| exact_fit | momentum | on | features | -0.028755 [-0.030281, -0.027229] (256) | +6.039062 [+5.638885, +6.439240] (256) |
| exact_fit | adam_metric | on | batch_gradient | +0.000000 [+0.000000, +0.000000] (256) | +0.000000 [+0.000000, +0.000000] (256) |
| exact_fit | adam_metric | on | sample_gradient | +0.000000 [+0.000000, +0.000000] (256) | +0.000000 [+0.000000, +0.000000] (256) |
| exact_fit | adam_metric | on | features | -0.036488 [-0.044153, -0.028823] (256) | +0.000000 [+0.000000, +0.000000] (256) |
| exact_fit | momentum | off | batch_gradient | +0.000000 [+0.000000, +0.000000] (256) | +0.000000 [+0.000000, +0.000000] (256) |
| exact_fit | momentum | off | sample_gradient | +0.000000 [+0.000000, +0.000000] (256) | +0.000000 [+0.000000, +0.000000] (256) |
| exact_fit | momentum | off | features | -0.026250 [-0.027850, -0.024651] (256) | +5.308594 [+4.895486, +5.721701] (256) |
| exact_fit | adam_metric | off | batch_gradient | +0.000000 [+0.000000, +0.000000] (256) | +0.000000 [+0.000000, +0.000000] (256) |
| exact_fit | adam_metric | off | sample_gradient | +0.000000 [+0.000000, +0.000000] (256) | +0.000000 [+0.000000, +0.000000] (256) |
| exact_fit | adam_metric | off | features | -0.031277 [-0.034947, -0.027606] (256) | +0.000000 [+0.000000, +0.000000] (256) |

## 4. Richer observations at the same rank-two capacity

These intervals compare the same representation capacity and execution controller. Each paired comparison retains all jointly observed target crossings.

| Condition | Controller | Interference | Contrast | Segment old difference |
|---|---|---|---|---|
| iid | momentum | on | sample_gradient_r2 minus batch_gradient_r2 | -0.000000 [-0.000000, +0.000000] (256) |
| iid | momentum | on | features_r2 minus sample_gradient_r2 | +0.000000 [-0.000000, +0.000000] (256) |
| iid | adam_metric | on | sample_gradient_r2 minus batch_gradient_r2 | +0.000000 [-0.000000, +0.000000] (256) |
| iid | adam_metric | on | features_r2 minus sample_gradient_r2 | +0.000000 [-0.000000, +0.000000] (256) |
| iid | momentum | off | sample_gradient_r2 minus batch_gradient_r2 | +0.000000 [-0.000000, +0.000000] (256) |
| iid | momentum | off | features_r2 minus sample_gradient_r2 | -0.000000 [-0.000000, +0.000000] (256) |
| iid | adam_metric | off | sample_gradient_r2 minus batch_gradient_r2 | +0.000000 [-0.000000, +0.000000] (256) |
| iid | adam_metric | off | features_r2 minus sample_gradient_r2 | -0.000000 [-0.000000, +0.000000] (256) |
| balanced | momentum | on | sample_gradient_r2 minus batch_gradient_r2 | +0.000000 [-0.000000, +0.000000] (256) |
| balanced | momentum | on | features_r2 minus sample_gradient_r2 | -0.000000 [-0.000000, +0.000000] (256) |
| balanced | adam_metric | on | sample_gradient_r2 minus batch_gradient_r2 | -0.000969 [-0.001163, -0.000776] (256) |
| balanced | adam_metric | on | features_r2 minus sample_gradient_r2 | -0.000000 [-0.000000, +0.000000] (256) |
| balanced | momentum | off | sample_gradient_r2 minus batch_gradient_r2 | -0.038197 [-0.038197, -0.038197] (256) |
| balanced | momentum | off | features_r2 minus sample_gradient_r2 | -0.000000 [-0.000000, +0.000000] (256) |
| balanced | adam_metric | off | sample_gradient_r2 minus batch_gradient_r2 | -0.038081 [-0.038771, -0.037391] (256) |
| balanced | adam_metric | off | features_r2 minus sample_gradient_r2 | +0.000000 [-0.000000, +0.000000] (256) |
| exact_fit | momentum | on | sample_gradient_r2 minus batch_gradient_r2 | +0.000000 [+0.000000, +0.000000] (256) |
| exact_fit | momentum | on | features_r2 minus sample_gradient_r2 | -0.038197 [-0.038197, -0.038197] (256) |
| exact_fit | adam_metric | on | sample_gradient_r2 minus batch_gradient_r2 | +0.000000 [+0.000000, +0.000000] (256) |
| exact_fit | adam_metric | on | features_r2 minus sample_gradient_r2 | -0.040157 [-0.041071, -0.039243] (256) |
| exact_fit | momentum | off | sample_gradient_r2 minus batch_gradient_r2 | +0.000000 [+0.000000, +0.000000] (256) |
| exact_fit | momentum | off | features_r2 minus sample_gradient_r2 | -0.038197 [-0.038197, -0.038197] (256) |
| exact_fit | adam_metric | off | sample_gradient_r2 minus batch_gradient_r2 | +0.000000 [+0.000000, +0.000000] (256) |
| exact_fit | adam_metric | off | features_r2 minus sample_gradient_r2 | -0.039201 [-0.040103, -0.038299] (256) |

## 5. Fixed-update budget outcomes on the second direction

All entries are actual iterates. A single shared learning rate does not equate optimizers' effective step sizes. These results are a controller ablation, not a tuned compute–retention frontier.

| Condition | Controller | Representation | Old @2 | New @2 | Old @16 | New @16 | Old @32 | New @32 | Old @96 | New @96 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| iid | momentum | batch_gradient_r2 | 0.000002 | 0.488447 | 0.000002 | 0.232479 | 0.000002 | 0.043890 | 0.000002 | 0.000049 |
| iid | momentum | sample_gradient_r2 | 0.000002 | 0.488447 | 0.000002 | 0.232479 | 0.000002 | 0.043890 | 0.000002 | 0.000049 |
| iid | momentum | features_r2 | 0.000002 | 0.488447 | 0.000002 | 0.232479 | 0.000002 | 0.043890 | 0.000002 | 0.000049 |
| iid | momentum | v08_shadow | 0.000071 | 0.477238 | 0.042540 | 0.087668 | 0.139218 | 0.001773 | 0.123193 | 0.000028 |
| iid | momentum | oracle | 0.000002 | 0.488447 | 0.000002 | 0.232479 | 0.000002 | 0.043890 | 0.000002 | 0.000049 |
| iid | momentum | empty | 0.000071 | 0.477115 | 0.042935 | 0.086543 | 0.139897 | 0.001909 | 0.123230 | 0.000028 |
| iid | adam_metric | batch_gradient_r2 | 0.000002 | 0.170986 | 0.000002 | 0.071186 | 0.000002 | 0.005280 | 0.000002 | 0.000044 |
| iid | adam_metric | sample_gradient_r2 | 0.000002 | 0.170986 | 0.000002 | 0.071186 | 0.000002 | 0.005280 | 0.000002 | 0.000044 |
| iid | adam_metric | features_r2 | 0.000002 | 0.170986 | 0.000002 | 0.071186 | 0.000002 | 0.005280 | 0.000002 | 0.000044 |
| iid | adam_metric | v08_shadow | 0.053117 | 0.056302 | 0.098646 | 0.013487 | 0.132115 | 0.006593 | 0.115791 | 0.000061 |
| iid | adam_metric | oracle | 0.000002 | 0.170986 | 0.000002 | 0.071186 | 0.000002 | 0.005280 | 0.000002 | 0.000044 |
| iid | adam_metric | empty | 0.054624 | 0.054457 | 0.102652 | 0.012275 | 0.135950 | 0.006805 | 0.117570 | 0.000060 |
| balanced | momentum | batch_gradient_r2 | 0.000071 | 0.477151 | 0.042933 | 0.086544 | 0.139896 | 0.001910 | 0.123228 | 0.000028 |
| balanced | momentum | sample_gradient_r2 | 0.000002 | 0.488491 | 0.000002 | 0.232501 | 0.000002 | 0.043893 | 0.000002 | 0.000049 |
| balanced | momentum | features_r2 | 0.000002 | 0.488491 | 0.000002 | 0.232501 | 0.000002 | 0.043893 | 0.000002 | 0.000049 |
| balanced | momentum | v08_shadow | 0.000071 | 0.477151 | 0.042933 | 0.086544 | 0.139896 | 0.001910 | 0.123228 | 0.000028 |
| balanced | momentum | oracle | 0.000002 | 0.488491 | 0.000002 | 0.232501 | 0.000002 | 0.043893 | 0.000002 | 0.000049 |
| balanced | momentum | empty | 0.000071 | 0.477151 | 0.042934 | 0.086544 | 0.139897 | 0.001910 | 0.123229 | 0.000028 |
| balanced | adam_metric | batch_gradient_r2 | 0.059247 | 0.051003 | 0.112648 | 0.011587 | 0.145362 | 0.006998 | 0.124660 | 0.000059 |
| balanced | adam_metric | sample_gradient_r2 | 0.000002 | 0.160352 | 0.000002 | 0.073705 | 0.000002 | 0.006956 | 0.000002 | 0.000044 |
| balanced | adam_metric | features_r2 | 0.000002 | 0.160352 | 0.000002 | 0.073705 | 0.000002 | 0.006956 | 0.000002 | 0.000044 |
| balanced | adam_metric | v08_shadow | 0.059247 | 0.051003 | 0.112648 | 0.011587 | 0.145362 | 0.006998 | 0.124660 | 0.000059 |
| balanced | adam_metric | oracle | 0.000002 | 0.160352 | 0.000002 | 0.073705 | 0.000002 | 0.006956 | 0.000002 | 0.000044 |
| balanced | adam_metric | empty | 0.059496 | 0.050729 | 0.113481 | 0.011466 | 0.146169 | 0.007042 | 0.125165 | 0.000059 |
| exact_fit | momentum | batch_gradient_r2 | 0.000069 | 0.477151 | 0.042932 | 0.086544 | 0.139895 | 0.001910 | 0.123226 | 0.000028 |
| exact_fit | momentum | sample_gradient_r2 | 0.000069 | 0.477151 | 0.042932 | 0.086544 | 0.139895 | 0.001910 | 0.123226 | 0.000028 |
| exact_fit | momentum | features_r2 | 0.000000 | 0.488491 | 0.000000 | 0.232501 | 0.000000 | 0.043893 | 0.000000 | 0.000049 |
| exact_fit | momentum | v08_shadow | 0.000069 | 0.477151 | 0.042932 | 0.086544 | 0.139895 | 0.001910 | 0.123226 | 0.000028 |
| exact_fit | momentum | oracle | 0.000000 | 0.488491 | 0.000000 | 0.232501 | 0.000000 | 0.043893 | 0.000000 | 0.000049 |
| exact_fit | momentum | empty | 0.000069 | 0.477151 | 0.042932 | 0.086544 | 0.139895 | 0.001910 | 0.123226 | 0.000028 |
| exact_fit | adam_metric | batch_gradient_r2 | 0.151175 | 0.004492 | 0.232808 | 0.066453 | 0.132452 | 0.009190 | 0.128005 | 0.000087 |
| exact_fit | adam_metric | sample_gradient_r2 | 0.151175 | 0.004492 | 0.232808 | 0.066453 | 0.132452 | 0.009190 | 0.128005 | 0.000087 |
| exact_fit | adam_metric | features_r2 | 0.000000 | 0.007172 | 0.000000 | 0.033617 | 0.000000 | 0.009163 | 0.000000 | 0.000067 |
| exact_fit | adam_metric | v08_shadow | 0.151175 | 0.004492 | 0.232808 | 0.066453 | 0.132452 | 0.009190 | 0.128005 | 0.000087 |
| exact_fit | adam_metric | oracle | 0.000000 | 0.007172 | 0.000000 | 0.033617 | 0.000000 | 0.009163 | 0.000000 | 0.000067 |
| exact_fit | adam_metric | empty | 0.151175 | 0.004492 | 0.232808 | 0.066453 | 0.132452 | 0.009190 | 0.128005 | 0.000087 |

## 6. Unmodified v0.8 on independent seeds

This table runs the original `direction_v08/run.py` without changing its Oja rule, gate, controller, or initialization. It is separate from `v08_shadow`, whose basis is frozen after common momentum training in the diagnostic above. Original v0.8 interpolation convention is preserved.

| Scenario | Track | Arm | Switch old | Matched old | Coverage | Reach | Revisit | Alignment |
|---|---|---|---:|---:|---:|---:|---:|---:|
| rank2_on | fork | momentum | 0.00000182 | 0.03817789 | 256/256 | 15.74 | 33.00 | — |
| rank2_on | fork | adam | 0.00000182 | 0.02136448 | 256/256 | 2.13 | 4.50 | — |
| rank2_on | fork | selective | 0.00000182 | 0.00152831 | 256/256 | 25.23 | 4.70 | 0.989025 |
| rank2_on | fork | rotating | 0.00000182 | 0.00652267 | 256/256 | 28.60 | 33.00 | 0.958916 |
| rank2_on | fork | oracle | 0.00000182 | 0.00000182 | 256/256 | 25.42 | 0.00 | — |
| rank2_on | online | momentum | 0.00000182 | 0.03817789 | 256/256 | 15.74 | 33.00 | — |
| rank2_on | online | adam | 0.00013421 | 0.02634636 | 256/256 | 2.01 | 4.69 | — |
| rank2_on | online | selective | 0.00000630 | 0.00190892 | 256/256 | 25.22 | 5.96 | 0.986431 |
| rank2_on | online | rotating | 0.00000614 | 0.00933203 | 256/256 | 28.85 | 33.00 | 0.934705 |
| rank2_on | online | oracle | 0.00000182 | 0.00000182 | 256/256 | 25.42 | 0.00 | — |
| rank2_off | fork | momentum | 0.00000182 | 0.03820048 | 256/256 | 15.74 | 33.00 | — |
| rank2_off | fork | adam | 0.00000182 | 0.03615015 | 256/256 | 2.02 | 4.09 | — |
| rank2_off | fork | selective | 0.00000182 | 0.03819574 | 256/256 | 15.81 | 33.00 | 0.010975 |
| rank2_off | fork | rotating | 0.00000182 | 0.03972819 | 256/256 | 16.45 | 33.00 | 0.041084 |
| rank2_off | fork | oracle | 0.00000182 | 0.00000182 | 256/256 | 25.42 | 0.00 | — |
| rank2_off | online | momentum | 0.00000182 | 0.03820048 | 256/256 | 15.74 | 33.00 | — |
| rank2_off | online | adam | 0.00013421 | 0.03681257 | 256/256 | 2.00 | 4.30 | — |
| rank2_off | online | selective | 0.00000630 | 0.03819801 | 256/256 | 15.84 | 33.00 | 0.013569 |
| rank2_off | online | rotating | 0.00000614 | 0.04088204 | 256/256 | 16.97 | 33.00 | 0.065295 |
| rank2_off | online | oracle | 0.00000182 | 0.00000182 | 256/256 | 25.42 | 0.00 | — |

## 7. Cost and limitations

For the 64-parameter float64 diagnostic, nominal persistent float-state bytes are: momentum 512; Adam 1024; momentum plus two learned basis vectors and eigenvalues 1552; Adam plus that basis 2064. FP32 analogues halve these counts. The vectorized experiment also holds concurrent arms, input batches, and temporary eigenspaces, so these are algorithm-state accounting, not process peak-memory measurements. No neural-network or GPU overhead was measured.

The feature statistic is an exact Hessian here because the model is linear and the loss is squared error. Using layer activations in a nonlinear network introduces an approximation and may protect irrelevant directions. Frozen full-rank protection would eventually remove all plasticity as more independent task directions accumulate. Autonomous admission, replacement, task recurrence, nonlinear drift, and a near-Adam state implementation remain untested.

Raw data (losslessly compressed): [identification.csv.gz](identification.csv.gz), [control.csv.gz](control.csv.gz), [v08_reproduction.csv.gz](v08_reproduction.csv.gz). [Compressed manifest](compressed_manifest.json) records both compressed and original CSV SHA-256 hashes; original hashes also remain in metadata.json. The full controller CSV contains both interference directions and all capacities; no seed is removed for poor performance. The summarizer reads a local uncompressed CSV when present, otherwise the corresponding .csv.gz.
