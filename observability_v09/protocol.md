# v0.9 observability and capacity diagnostic — frozen protocol

This is a mechanism diagnostic, not a deployable continual optimizer. It is based on the `direction_v08` snapshot at commit `56848308014a813034c0f70f0b44744f94fd6707`. No original result files are replaced. Protocol and implementation are written before evaluation. Evaluation seeds are **79000–79255**, distinct from v0.8's seeds. There is no threshold or learning-rate selection on these seeds.

## Questions and observations

The old population excess loss is `0.5*((theta.u-1)^2+(theta.w)^2)` for random orthonormal `u,w,v` in 64 dimensions. Batch size 32, 192 old updates, 96 new updates, 32 revisit updates. Shared old training uses momentum beta 0.9, learning rate 0.04. All estimators are shadows of exactly this trajectory and do not alter it. In the exact-fit condition the old coefficient is initialized at `(1,0)` and there is no observation noise; it is a separate local-identifiability stress test, not a from-zero learning result.

Three old-data conditions:

1. **iid:** exactly the finite Gaussian-feature model and noise SD 0.05 from v0.8. Samples have `x=z1*u+z2*w`, `y=z1+0.05*e`.
2. **balanced:** draw 16 independent triples `(z1,z2,e)` and pair each with `(z1,-z2,e)`. Thus the cross-feature moment and noise component in `w` cancel within each batch at `theta.w=0`, while per-example gradient components need not vanish. Population covariance remains the identity on the old two-dimensional span.
3. **exact_fit:** iid Gaussian inputs, zero noise, initialization at the exact old optimum. Aggregate and per-example loss gradients are identically zero; input covariance still has rank two.

Three observation sources: aggregate batch gradient `g`, per-example gradients `r_i*x_i`, and features `x_i`. For squared linear regression, `E[x*x^T]` is exactly the Hessian / generalized Gauss–Newton matrix; this is not generally true for hidden-network activations. Two capacities `r=1,2` are crossed with each source. Each shadow uses an incremental PSD eigensketch: append observed orthogonal residual directions above a fixed relative tolerance (`1e-10`), add the observed second-moment contribution, keep the top `r` eigenpairs. Do not fill missing ranks with random vectors. A batch's second moment is averaged over its samples. The eigenpairs are retained in float64 for numerical diagnostics, not to claim an optimized implementation. Stored basis rank is reported explicitly, along with squared projection coverage of `u,w,v` and retained eigenvalues. A full online copy of v0.8's gated Oja rank-one estimator is also a shadow of the same old trajectory. The true old span is a privileged oracle.

## Controlled use of the learned representation

At the shared checkpoint, freeze each learned basis and fork identical parameters, momentum, and shadow Adam second moments. Freezing uses the known boundary and is explicitly a privileged **diagnostic control**. It isolates observability and representation from continual memory admission/eviction. New inputs have direction `a=u+v` (target 2) or `a=w+v` (target 1). Both new objectives are compatible with the old optimum. New and revisit innovations are paired across methods, interference cases, and observation conditions for each seed.

For each frozen representation, compare:

- Euclidean projected momentum: `s0=-eta*mhat`, `s=s0-Q*(Q^T*s0)`.
- Metric projected Adam: `D=diag(1/(sqrt(vhat)+1e-8))`, `s0=-eta*D*mhat`, `s=s0-D*Q*(Q^T*D*Q)^(-1)*Q^T*s0`.

Ordinary momentum and Adam are obtained with an empty basis. The fixed learning rate is 0.04 in every arm. These are controller diagnostics at one learning rate, **not** a tuned speed–retention frontier or a fair universal Adam-speed claim. Adam plus rank-two parameter-space memory uses four parameter-sized float states, versus two for Adam; it is deliberately an over-budget diagnostic. The proposed near-Adam-budget method is outside this experiment.

On revisit, disable frozen protection for all arms so recovery is measured under the shared base controller; this also uses the known boundary. Therefore revisit estimates isolate retained parameter state and do not test an autonomous unfreezing mechanism. Separately reproduce unmodified v0.8's online and fork behavior on the new iid seeds; report it independently instead of calling frozen projection v0.8.

## Locked endpoints and interpretation

Primary identification endpoint: squared coverage `||Q^T*w||^2`, together with realized rank, for the three observation sources at rank two. The decisive contrast is **rank-two batch-gradient memory in iid versus balanced**. The rich-observation contrast is **rank-two batch gradients versus per-example gradients in balanced**. Exact fit tests whether either loss-gradient source can identify a locally sensitive but unexcited direction.

Primary control endpoint: true old excess loss at the first line-segment crossing of new excess loss 0.10 (v0.8 convention); additionally report loss at the first actual discrete iterate meeting that threshold, its update count, and coverage. Segment interpolation is only an evaluation measurement, not an executed early-stop update; fractional interpolated time is reported separately. Misses are capped at 97 for reach, 33 for revisit. Require at least 95% joint coverage for efficacy contrasts. Report fixed-budget old/new losses at updates 2, 16, 32, and 96; old loss at switch; recovery to old loss <=0.005; and actual old acquisition. Marginal paired 95% t intervals are diagnostic and not multiplicity adjusted.

Support for a capacity/extraction explanation in the original v0.8 distribution requires aggregate rank two to cover the second direction and suppress its interference under the common controller. Support for an observation barrier requires aggregate rank two to fail when cancellation removes that direction, while richer observations of the same rank recover it. Identically zero gradients at exact fit cannot demonstrate a benefit of enlarging gradient memory.

## Scope, reproducibility, and cost

Use NumPy, one BLAS thread, CPU only. Outputs: per-seed identification and controller CSV files, v0.8 reproduction CSV, summary Markdown, and metadata including NumPy/Python versions, wall time, seed count, file SHA-256s, and explicit float-state byte counts. Bound the job to several minutes and keep each artifact below 16 MiB. Wall time is the diagnostic program's total CPU experiment time; it is not neural-network training overhead. No GPU, end-to-end neural training time, or peak GPU memory is measured.
