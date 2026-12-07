# Next-stage gate: autonomous memory and near-Adam cost

Status: **prospective proposal, not executed and not a pre-registration of the completed v0.9 diagnostic**. The 256 v0.9 evaluation seeds are now spent and must not be reused for tuning. No claim is made that the proposed optimizer has passed these gates.

## Candidate to implement

Keep the full Adam first and second moments. For each matrix layer, maintain a small input-space basis, a compressed response anchor, and a bounded candidate sketch. Protect accumulated response drift using the metric proximal rule in the [Chinese review](../OptCL_Pro复核与v09判别实验_2026-12-07.md). Take candidate statistics from current forward activations; do not materialize per-example parameter gradients. This changes the optimizer information interface and must be disclosed.

Candidate directions do not constrain learning. Promote only after independent batch support, stable principal angles, and sustained low *unconstrained* Adam update demand. A concrete initial hypothesis uses 16-batch checks, at least 32 batches of support, maximum principal-angle sine <=0.1 for two windows, activation energy fraction >=1e-3, and normalized unconstrained update energy <=1e-4 for two windows. Normalize with EMA of ||WV||_F^2 plus (rank/input_width)||W||_F^2 plus epsilon. Validate scale behavior on calibration streams before freezing the real evaluation protocol. These numbers are proposals, not tested optimal hyperparameters.

Protected bases and anchors are retained when gradients change. Coordinate rotations within the same span must transform anchors consistently. With no free slots, initially stop admission and report unprotected residual energy and capacity saturation. Do not silently overwrite old directions. A separate replacement study is required if this conservative rule fails long sequences.

## Experiments before a network claim

Use distinct calibration and evaluation streams, for example calibration 81000–81127 and final evaluation 82000–82255, after checking that these seeds have not been used by any concurrent project work. Freeze a concrete protocol before launching. Task labels and boundaries are available only to the evaluator.

Include iid finite batches, balanced cancellation, zero/near-zero residual, intermittent old directions, shorter-than-maturity episodes, gradual drift, observation noise outside the old sensitive span, conflicting tasks, and old rank 1/2/4/8 with fixed memory. Cross the input covariance spectrum with downstream gains: low input variance must sometimes correspond to high loss sensitivity. Revisit old tasks without telling the optimizer when the revisit happens.

Use matched checkpoints to diagnose modules, and independently run a complete online track from initialization. Only the latter can support an autonomous optimizer claim. Separate a common-learning-rate control from a fair tuning comparison. For the latter, provide equal calibration search budgets to momentum, Adam, and the candidate and freeze selections before the held-out test. An example small learning-rate grid is {0.01, 0.02, 0.04, 0.08}; choose based on an explicitly recorded retention/adaptation objective, not by test-set ranking. Report all evaluated settings as a Pareto frontier as well as the chosen setting.

## Proposed acceptance criteria

The thresholds below are engineering research gates chosen prospectively. They are not universal statistical definitions of success.

| Axis | Gate |
|---|---|
| Old acquisition | Old loss <=0.005 before interference in at least 95% of the paired online streams; report mean, distribution and failures. |
| Coverage | At least 95% of streams reach new loss <=0.10; include misses, do not compare only successful subsets. |
| Retention | Old loss <=0.005 at target progress and at least 80% lower than the calibrated Adam baseline, for each interference direction. Include paired intervals. |
| Adaptation | Mean capped actual-iterate target time <=1.25x Adam. Report interpolation only as a distinct diagnostic. |
| Fixed budgets | Report actual old/new losses at 2,16,32,96 steps and the full learning curves. Investigate any material loss of new learning hidden by first crossing. |
| Wall-clock target time | <=1.30x Adam in a representative matrix/network workload, including observation, sketching, projection and optimizer updates. |
| Persistent state | <=1.10x the bytes of the corresponding Adam implementation, including all candidate memories, anchors, scalars and precision. |
| Peak memory | Measure complete training peak including activations, solver/QR/SVD workspace, and temporary projections; report the ratio and absolute bytes. Do not substitute state counting. |
| Return | Report the fraction already below old loss 0.005, capped recovery time, and damage to the newer task during recovery; the optimizer must infer its own behavior. |
| Capacity saturation | State how many protected directions and candidate directions exist at every checkpoint; record the unprotected residual energy and old loss after any deletion. |

Current evidence: the v0.9 metric-projected Adam controller takes about 3.00 updates versus about 2.04 for ordinary Adam in the iid off-axis diagnostic, a ratio near 1.47. It therefore does **not** already satisfy the proposed <=1.25 adaptation gate. No neural runtime or peak GPU memory was measured. The completed diagnostic also uses privileged boundary freezing and roughly twice Adam's float state in the parameter-vector setting.

## Required module comparisons

At equal byte budgets compare single-direction and multi-direction memory, aggregate-gradient and activation observations, immediate and delayed consolidation, with and without the compressed response anchor, Euclidean and exact metric final-step protection, and the proposed method against plain Adam. Include GPM/SGP/OWM-inspired controls with their information privileges labeled. Do not present a known-invalid pre-Adam gradient projection as the only projection baseline.

Exact row-wise Adam metrics require forming a different r-by-r Gram matrix per output row: arithmetic can scale as O(output_width * input_width * r^2), plus solves. A shared metric is an approximation and needs its own label and results. Use output-row chunks to bound workspace; count the cost of all chunks. A single backward call is not a sufficient efficiency metric.

## Small network after the gate

Use a two-layer MLP with a shared classifier under a domain-incremental stream and hidden boundaries. Begin with fixed representations and a trained linear head to check the structural prediction, then train the full network to test representation drift. Use a fixed data split and multiple independent stream seeds. Report average old-task accuracy, average forgetting, current-task learning curves, recovery, update count, end-to-end time and measured optimizer state/peak memory. Repeat at one larger width so the matrix-sharing budget claim is tested instead of inferred from the scalar toy.

## Stop or change direction when

- Identical-statistic rank two fails the original iid diagnostic: fix estimation or numerical admission before arguing information impossibility.
- Richer observations still fail the balanced or exact-fit diagnostic: inspect the observer and projection implementation.
- Only high-activation-energy directions are retained while loss-sensitive low-energy directions are lost: add a separately budgeted output-sensitivity signal or reject the input-only proxy.
- A method attains retention primarily by slowing adaptation beyond the predeclared gate: do not advance the claim that it preserves Adam's learning speed.
- A task-free gate locks unlearned structure or never consolidates short tasks: revise consolidation before scaling the network.
- A fixed memory saturates and only protects the earliest tasks: require a replacement/compression result before claiming long-horizon utility.
