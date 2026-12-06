# Cross-time gradient signal estimator: derivation and limitations

This appendix concerns a proposed scalar diagnostic, not demonstrated continual-learning performance. The reference momentum is updated with a fixed beta and is **never reset or modified by the detector**. The detector may change the executed parameter step. No additional parameter-sized vector is introduced.

## 1. Exact online representation

After n observed gradients, let c_i=(1-beta) beta^(n-i), w=sum_i c_i=1-beta^n, and v=sum_i c_i^2. The existing momentum is m=sum_i c_i g_i. Maintain one additional scalar

\[
r_n=\beta^2 r_{n-1}+(1-\beta)^2\|g_n\|^2.
\]

Then r_n=sum_i c_i^2 ||g_i||^2 exactly in real arithmetic. Define normalized weights p_i=c_i/w and nu=sum_i p_i^2=v/w^2. The normalized reference is h=m/w. The proposed signed historical signal estimate is

\[
\boxed{C_n=\frac{\|m\|^2-r_n}{w^2-v}
=\frac{\|h\|^2-\sum_i p_i^2\|g_i\|^2}{1-\nu}
=\sum_{i\ne j}\frac{p_i p_j}{1-\nu}g_i^Tg_j.}
\]

Thus C is an average of **cross-time** inner products; every self-product has been removed. It is a weighted U-statistic. It can be negative. Clipping C to zero destroys its unbiased null baseline and should not be done.

For the next current gradient g, use

\[
\boxed{D=C_n-g^Th.}
\]

This replaces a target proportional to the current noisy squared gradient norm. Neither the reference m nor r is reset on detection, so the fixed-weight interpretation remains valid on an exogenous gradient stream. In a neural network, executed steps change future gradient distributions; the fixed-mean null remains only a local diagnostic model.

Closed forms when beta is constant are

\[
v=\frac{1-\beta}{1+\beta}(1-\beta^{2n}),\qquad
\nu=\frac{1-\beta}{1+\beta}\frac{1+\beta^n}{1-\beta^n}.
\]

Alternatively, update the scalar masses by w+=beta*w+(1-beta) and v+=beta^2*v+(1-beta)^2. All calculations for D use the old state; incorporate the current gradient only after computing its score.

### Preferred implementation: store C directly, not r

The r representation proves the cross-time identity, but a cheaper and more stable implementation stores the signed C scalar itself. Let ell_n=g_n^T h_(n-1), evaluated before the ordinary reference-momentum update. Since

\[
\|m_n\|^2-r_n
=\beta^2(\|m_{n-1}\|^2-r_{n-1})
+2\beta(1-\beta)w_{n-1}\ell_n,
\]

and

\[
w_n^2-v_n=\frac{2\beta}{1+\beta}(1-\beta^n)(1-\beta^{n-1}),
\]

the exact recurrence, for n>=2, is

\[
\boxed{a_n=\frac{1-\beta^2}{1-\beta^n},\qquad
C_n=(1-a_n)C_{n-1}+a_n\ell_n.}
\]

At n=2, a_2=1 and C_2=g_1^T g_2. At n=1 there is no pair; initialize the reference momentum only. At the current step, score D_n=C_(n-1)-ell_n before updating C. Detection requires at least two old gradients and usually a longer scale-estimation warmup.

This representation uses one existing gradient-momentum inner product and one scalar update. It does not require computing ||m||^2-r, storing r, or adding another vector. Only one of the equivalent scalar representations is needed. At steady state a_n tends to 1-beta^2: C is an EMA, with decay beta^2, of past prequential gradient-momentum alignments. Never reset C or the reference momentum in response to the detector.

## 2. Null expectation under a martingale condition

Let F_j contain observations through gradient j. Suppose the conditional gradient mean is the same deterministic vector mu:

\[
E[g_j\mid F_{j-1}]=\mu,
\]

and each gradient has finite second moment. Full independence, Gaussianity, identical covariance, and isotropic covariance are **not** needed for the following expectation result.

For i<j, since g_i is measurable with respect to F_(j-1),

\[
E[g_i^Tg_j]=E[g_i^T E(g_j\mid F_{j-1})]
=E[g_i]^T\mu=\|\mu\|^2.
\]

The nonnegative cross-pair weights sum to one, hence E[C_n]=||mu||^2. The current h is predictable and E[h]=mu, so E[g^T h]=||mu||^2. Therefore

\[
\boxed{E[D]=0.}
\]

This continues to hold when noise covariance changes across time or depends on past observations, provided the conditional mean condition holds. It does **not** make D a martingale difference: E[D|F_n]=C_n-mu^T h is generally nonzero. Therefore a Gaussian tail threshold, Student t label, or anytime false-alarm guarantee cannot be attached to an EMA-normalized D without further analysis or empirical calibration.

### A useful steady-state extension to correlated gradients

For a weakly stationary, finite-second-moment gradient process, an infinite-history EMA gives ell_t=g_t^T m_(t-1) a time-invariant finite mean, even if gradients are autocorrelated. The steady-state scalar recursion C_t=beta^2 C_(t-1)+(1-beta^2)ell_t therefore has E[C_t]=E[ell_t], giving E[D_t]=0. Equivalently, the lag weights of historical cross-pairs exactly match the lag weights of the current-gradient/old-momentum alignment in this limit.

This is an asymptotic/steady-state expectation statement. Finite initialization can create startup bias for correlated gradients, and serial correlation still affects threshold crossings. It is not a finite-sample false-alarm or confidence guarantee.

## 3. Mean changes

If all historical gradients have deterministic conditional mean mu_old, and the current gradient has deterministic conditional mean mu_new, then

\[
\boxed{E[D]=\|\mu_{old}\|^2-\mu_{new}^T\mu_{old}.}
\]

This is positive for reversal, orthogonal rotation, and a decrease of magnitude along the old direction. It need not be positive for a same-direction increase. It measures a mismatch of historical signal and current support, not every form of drift and not population descent by itself.

For a deterministic time-varying historical mean sequence mu_i, put mu_bar=sum_i p_i mu_i. The exact expectation is

\[
E[D]=\frac{\|\bar\mu\|^2-\sum_i p_i^2\|\mu_i\|^2}{1-\nu}
-\mu_{current}^T\bar\mu.
\]

After a change, mixed old/new means therefore modify the response. When means are random and depend on the optimization trajectory, pairwise factorization into deterministic mu_i^T mu_j is not generally valid.

## 4. Why matched-beta Bessel noise subtraction is weaker

An alternative stores q=sum_i c_i ||g_i||^2, defines q_bar=q/w, and estimates

\[
\widehat N=\frac{q_{bar}-\|h\|^2}{1-\nu},\qquad
D_B=\|h\|^2-g^Th-\nu\widehat N.
\]

The weighted variance is nonnegative and is unbiased for tr(Sigma) with a common mean and common covariance. Correlation between h and N_hat does not invalidate E[D_B]=0 in that homogeneous case.

But with independent/common-mean historical gradients having noise traces N_i,

\[
\boxed{E[D_B]=\frac{\sum_i p_i^2 N_i-\nu\sum_i p_i N_i}{1-\nu}.}
\]

A variance increase concentrated in recent high-weight samples can make this positive without any mean change. The cross-time estimator removes the self-products individually and avoids this mean bias. It does not eliminate increased dispersion or prevent a stale scale estimate from causing extra alarms.

## 5. Variance: an optional Gaussian calculation

For independent Gaussian gradients with one historical mean mu_o, a current mean mu_c, historical covariances Sigma_i, and current covariance Sigma_c, define

\[
b_i=\frac{p_i(1-p_i)}{1-\nu},\quad
\ell_i=2b_i\mu_o-p_i\mu_c,\quad
A_{ij}=\frac{p_i p_j}{1-\nu}\ (i\ne j),\quad A_{ii}=0.
\]

Expanding the linear and quadratic centered Gaussian terms gives

\[
\boxed{\operatorname{Var}(D)
=\sum_i \ell_i^T\Sigma_i\ell_i
+\mu_o^T\Sigma_c\mu_o
+2\sum_{i\ne j}A_{ij}^2\operatorname{tr}(\Sigma_i\Sigma_j)
+\sum_i p_i^2\operatorname{tr}(\Sigma_c\Sigma_i).}
\]

For the homogeneous null, let d_i=2b_i-p_i and kappa4=sum_i p_i^4. This reduces to

\[
\operatorname{Var}(D)
=\left(1+\sum_i d_i^2\right)\mu^T\Sigma\mu
+\left[\nu+\frac{2(\nu^2-\kappa_4)}{(1-\nu)^2}\right]\operatorname{tr}(\Sigma^2).
\]

This formula uses the full covariance through its quadratic forms and traces; no isotropic variance/dimension shortcut is involved. The practical detector need not compute it: it is an oracle check for controlled probes. The production EMA of D^2 is an empirical scale, not an exact conditional variance.

## 6. A distribution-free but loose scale bound

If, in addition to the constant conditional mean, every gradient satisfies

\[
E[\|g_j\|^2\mid F_{j-1}]\le M^2,
\]

then for i<j, E[(g_i^T g_j)^2] <= M^4. Since C is a convex combination of cross-pair inner products, Jensen gives E[C^2] <= M^4. Also E[(g^T h)^2] <= M^4. Consequently

\[
E[D^2]\le 4M^4.
\]

Under the null E[D]=0, this bounds the unconditional variance. It is usually too loose for a fast optimizer detector. Finite marginal second moments alone do not guarantee a finite variance of D under arbitrary dependent heteroscedasticity. Neither this bound nor the Gaussian calculation supplies an anytime testing guarantee for repeated, correlated D scores.

## 7. Implementation edge cases and algorithm scope

- n=1 gives w^2-v=0: no cross-time pair exists. Skip detection until at least two observations, and normally use a longer empirical warmup for scale estimation.
- beta=0 also gives only one nonzero temporal weight. There is no historical momentum lag to test; disable this diagnostic for that block rather than divide by an epsilon.
- beta near zero or early n can be poorly conditioned. Use float64 scalar reductions and explicit denominator checks; do not disguise a zero denominator as a valid estimate.
- m can stay in FP32 for the two-vector state budget. Finite-precision cancellation in ||m||^2-r can affect very small signals; signed values are legitimate and must not be clipped just because they are negative.
- If using the r representation, update it with beta^2 and (1-beta)^2, not beta and (1-beta). If storing C directly, use the exact gain a_n above. Use old reference state for current D.
- Missing gradients should freeze the block reference, masses and local observed-gradient count consistently.
- Do not reset m or r when the controller activates. Repair only the executed proposal, then continue the reference EMA with its fixed beta.
- Choosing a predictable base direction and an empirical gate does not prove current population loss decreases. Historical proxy feasibility remains a separate property of the chosen projection.
- A rapid change of noise variance leaves E[D]=0 under the null but can make the old normalization scale inaccurate. This must be included in false-trigger probes.
- Strong serial correlation or a changing parameter point can create positive/negative cross-time signal even without a task boundary. Such cases require measurement, not an assumption that the null model remains exact.

## 8. Reproducible verification

Run `python verify_statistic.py`. The script uses 80,000 independent trials per case by default, fixed seed, chunked arrays, and four cases: fixed mean with anisotropic covariance; reversal; orthogonal change; and a fixed mean with historical/current noise variance jumps. It compares naive, Bessel-corrected, and cross-time statistics, checks the online compression against an explicit pair sum, and records Monte Carlo standard errors and the Gaussian oracle variance in `statistic_verification.json`.

These simulations check the statistic and its stated assumptions only. They are not results for a trained continual-learning optimizer.
