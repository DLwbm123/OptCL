# Directional confirmation: mathematical scope and information limits

This note documents a **mechanistic comparator**, not an accepted general
continual optimizer. It does not change the existing fixed-beta reference EMA.
The scalar settings are chosen in advance, not from a retained evaluation set.

## 1. What is being tested?

Let the old raw momentum be predictable from the history, and put

\[
u_t=m_{t-1}/\|m_{t-1}\|,\quad
x_t=g_t^T u_t,\quad
q_t=\|g_t\|^2-x_t^2,\quad
T_t=\frac{x_t}{\sqrt{q_t/(d-1)}}.
\]

The directional null is \(\mu_t^T u_t\ge0\), meaning that moving along minus
the old momentum is not a population-ascent direction to first order. It is
different from the null that the gradient mean never changed. Under a pure
variance increase, noisy momentum can itself become an ascent direction;
conversely, historical support can decline while the old direction remains
useful. A detector should therefore be evaluated both against change labels
and against the actual executed-step population-risk consequence.

The current gradient must not have entered the scored momentum. Otherwise,
\(g_t^T m_t\) contains \((1-\beta)\|g_t\|^2\), a self-product that can make
alignment look reassuring precisely when current noise is large.

## 2. A precise spherical-Gaussian guarantee

Conditionally on the past, suppose

\[
g_t\sim N(\mu_t,\sigma_t^2I_d),\qquad \sigma_t>0,
\quad d>1.
\]

The variance may change unpredictably in scale across steps, provided this
conditional model holds at the scored step; it is not estimated from a lagged
RMS. In an orthonormal basis with first axis \(u_t\),
\(x_t/\sigma_t\sim N(\lambda_t,1)\), where
\(\lambda_t=\mu_t^Tu_t/\sigma_t\), independently of
\(q_t/\sigma_t^2\), a noncentral chi-square variable with \(d-1\) degrees
of freedom and noncentrality
\(\|(I-u_tu_t^T)\mu_t\|^2/\sigma_t^2\).

For any negative threshold \(-c\), positive \(\lambda_t\) decreases the
lower-tail probability. A nonzero orthogonal mean stochastically increases
the denominator and also decreases that lower-tail probability. Therefore,
under the directional null,

\[
P(T_t\le t_{d-1}^{-1}(a)\mid\mathcal F_{t-1})\le a.
\]

At zero mean this is the usual central Student-t distribution. At a general
mean it is not the ordinary central Student-t law; the displayed inequality
is the relevant property. Temporal independence is unnecessary for this
conditional bound, but the conditional spherical-Gaussian model is necessary
for this derivation.

With \(a=\alpha/L\), the union bound gives a false alert probability at most
\(\alpha\) in one prespecified length-\(L\) window, provided the directional
null holds at every tested step in that window. This is not an anytime bound
over all rolling windows. If a start time is selected after seeing its
current gradient, that selected observation cannot be retroactively treated
as a fresh test. A valid stopping-time argument starts with later observations.
For multiple blocks, a full-model familywise bound needs an allocation such
as \(a=\alpha/(LK)\); the single-block threshold cannot be reused as an
all-model guarantee.

The comparator uses \(\alpha=.05,L=32\), so its fixed critical value is
\(t_{d-1}^{-1}(.05/32)\). It reuses the raw old momentum, makes three
float64 reductions and stores no adaptive scalar or parameter-sized vector.
Zero momentum is skipped. Dimension one is unsupported. When \(q=0\),
the implementation exposes a signed infinite score (zero if \(x=0\)) and
a degeneracy flag; it does not silently veto the alert. This makes rank-one
failure visible.

**Limit:** covariance anisotropy breaks the reference distribution. Rank-one
noise parallel to the old direction has no orthogonal noise energy; the
denominator can be zero while the numerator is highly noisy. In particular,
success on an isotropic 64-dimensional probe does not establish a general
optimizer claim.

## 3. Information limit in a harder rank-one case

Even a detector with the true direction, change time, noise variance and all
past observations cannot uniformly solve short-horizon detection at arbitrary
signal-to-noise ratios. Consider six independent postchange observations:

\[
H_0:X_i\sim N(+1,16),\qquad H_1:X_i\sim N(-1,16).
\]

The most powerful size-.05 test rejects when

\[
\bar X<1+\frac4{\sqrt6}\Phi^{-1}(.05).
\]

Its maximum power is

\[
\Phi\!\left(\Phi^{-1}(.05)+\frac{2\sqrt6}{4}\right)
\approx0.3372.
\]

For 90% power at size .05, the necessary sample count is

\[
n\ge\left(\frac42\right)^2
\left[\Phi^{-1}(.95)+\Phi^{-1}(.9)\right]^2
\approx34.26,
\]

or at least 35 samples. This is a **different, harder experiment with high
noise under both hypotheses**. It is not a lower bound on the published
mean-reversal experiment whose noise standard deviation stays at one.
It rules out a distribution-uniform promise, even without state restrictions.

## 4. Bounded relative support and opposition cosine

The alternative score

\[
R_t=\frac{2(C_{t-1}-\ell_t)}{|C_{t-1}|+|\ell_t|+\epsilon}
\]

is bounded by two in magnitude and invariant to a common scale change when
epsilon is negligible. It is a sensible empirical comparator, but it is not
mean-unbiased. With fixed \(C>0\), \(\ell=C+e\), small zero-mean noise and
negligible probability of crossing zero,

\[
E[R]\approx \frac{\operatorname{Var}(e)}{2C^2}>0.
\]

For \(C>0,\ell<0\), the score is identically two. Thus that part collapses
to an opposition event. The stored signed C must not be clipped or changed
to obtain a more convenient null; any eligibility filter must be separately
calibrated.

The opposition cosine \(-g^Tm/(\|g\|\|m\|)\) handles spherical norm bursts
more promptly than old-RMS normalization. Rank-one noise still gives cosine
plus or minus one regardless of its variance. Geometry-normalized scores do
not remove the need to test anisotropy and low projected SNR.

## 5. More directional noise information during one backward

For independent per-example losses in an affine layer with weights W,
activations \(x_i\) and per-example adjoints \(\delta_i\),

\[
\nabla_W\ell_i=\delta_i x_i^T,\qquad
r_i=\langle\nabla_W\ell_i,U\rangle=\delta_i^T U x_i,
\]

where U is the predictable old-momentum direction for that layer. Hooks in
the ordinary backward can compute these scalars and sum across layers for
each example. Adjoints from an averaged batch loss must be rescaled by the
batch size. This avoids materializing a batch-by-parameter gradient tensor.

The arithmetic is not free: computing \(Ux_i\) is an extra forward-style
matrix multiplication or convolution per layer, with temporary activation
storage and reductions. It uses one reverse pass but can add substantial
time. A generic JVP instead requires an additional tangent forward pass.
Neither should be described as mere reuse of the already aggregated gradient.

The current-batch sample variance of the projected \(r_i\) gives a direct
estimate of directional uncertainty without assuming isotropic parameter
noise. Student-t or concentration gates still need within-batch assumptions.
BatchNorm across examples and contrastive cross-example losses break the
simple independent-per-example interpretation. Weight sharing and repeated
layer use also need correct accumulation. Low information cannot be repaired
by changing the variance estimator alone.

## 6. Verification scope

The accompanying tests check exact geometry, scale invariance, a SciPy
Student-t threshold, zero and singular cases, absence of adaptive state,
input integrity, and fixed-direction spherical null tails at several scales.
These are mathematical/implementation checks, not evidence of learning or
retention gains. Detection results belong to the separately frozen study
protocol and its retained streams.
