"""Instantaneous directional Student-t comparator under spherical Gaussian noise.

This is a mechanistic comparator, not a validated general continual optimizer.
The directional null is mu_t.T @ old_m >= 0, not 'the mean never changed'.
Rank-one noise can invalidate the stated spherical-noise false-alert bound.
"""
from __future__ import annotations

import math
from numbers import Integral

import numpy as np
from scipy.stats import t as student_t


def _validate_vectors(g, old_m):
    if not isinstance(g, np.ndarray) or not isinstance(old_m, np.ndarray):
        raise TypeError("g and old_m must be NumPy arrays")
    if g.dtype not in (np.float32, np.float64) or old_m.dtype not in (np.float32, np.float64):
        raise TypeError("g and old_m must have float32 or float64 dtype")
    if g.shape != old_m.shape or g.size <= 1:
        raise ValueError("g and old_m need the same shape with dimension greater than one")
    if not np.all(np.isfinite(g)) or not np.all(np.isfinite(old_m)):
        raise FloatingPointError("g and old_m must contain only finite values")


def directional_statistic(g, old_m):
    """Score current g against the predictable, unmodified raw old momentum.

    The score is x/sqrt(q/(d-1)), where x=g.T u, u=old_m/||old_m||,
    and q=||g||^2-x^2. All three reductions accumulate in float64.
    A positive rescaling of either input leaves the score unchanged.

    No epsilon or silent veto hides the singular rank-one geometry:
    when q=0 the score is signed infinity, except x=0 gives score zero.
    A zero old momentum gives ready=False and no defined direction.
    """
    _validate_vectors(g, old_m)
    gflat, mflat = g.reshape(-1), old_m.reshape(-1)
    gg = float(np.einsum("i,i->", gflat, gflat, dtype=np.float64))
    mm = float(np.einsum("i,i->", mflat, mflat, dtype=np.float64))
    gm = float(np.einsum("i,i->", gflat, mflat, dtype=np.float64))
    if not all(math.isfinite(v) for v in (gg, mm, gm)):
        raise FloatingPointError("directional reduction overflow")
    if mm == 0.0:
        return {"ready": False, "zero_momentum": True, "degenerate": False,
                "score": 0.0, "x": 0.0, "q": gg, "gradient_squared_norm": gg,
                "momentum_squared_norm": mm, "inner_product": gm}
    x = gm/math.sqrt(mm)
    # q is mathematically nonnegative; clip negative roundoff to zero.
    q = max(gg-x*x, 0.0)
    if q == 0.0:
        score = math.copysign(math.inf, x) if x != 0.0 else 0.0
    else:
        score = x/math.sqrt(q/(g.size-1))
    return {"ready": True, "zero_momentum": False, "degenerate": q == 0.0,
            "score": float(score), "x": float(x), "q": float(q),
            "gradient_squared_norm": gg, "momentum_squared_norm": mm,
            "inner_product": gm}


class DirectionalMonitor:
    """Constant-state comparator with a fixed-window Bonferroni threshold.

    Call before the current gradient is incorporated into raw EMA old_m.
    n is the externally maintained count of prior observed gradients. Missing
    gradients should freeze both the reference momentum and that count.

    Under conditionally isotropic Gaussian noise and mu_t.T old_m >= 0 at
    every tested step, alpha/window is a conditional per-step tail bound.
    The union bound gives alpha for one prespecified window of that length.
    This is neither an anytime guarantee nor a mean-change false-alert bound.

    No mutable observation-dependent state is retained. The scalar settings
    and precomputed critical value are fixed throughout an experiment.
    """
    __slots__ = ("dimension", "alpha", "window", "warmup", "critical_value")

    def __init__(self, dimension, alpha=0.05, window=32, warmup=0):
        if not isinstance(dimension, Integral) or isinstance(dimension, bool) or dimension <= 1:
            raise ValueError("dimension must be an integer greater than one")
        if not math.isfinite(alpha) or not 0 < alpha < 1:
            raise ValueError("alpha must be in (0,1)")
        if not isinstance(window, Integral) or isinstance(window, bool) or window < 1:
            raise ValueError("window must be a positive integer")
        if not isinstance(warmup, Integral) or isinstance(warmup, bool) or warmup < 0:
            raise ValueError("warmup must be a nonnegative integer")
        self.dimension = int(dimension)
        self.alpha = float(alpha)
        self.window = int(window)
        self.warmup = int(warmup)
        self.critical_value = float(student_t.ppf(self.alpha/self.window, self.dimension-1))

    def observe(self, g, old_m, n):
        if not isinstance(n, Integral) or isinstance(n, bool) or n < 0:
            raise ValueError("n must be a nonnegative integer past-gradient count")
        stats = directional_statistic(g, old_m)
        if g.size != self.dimension:
            raise ValueError("input dimension differs from the monitor dimension")
        active = bool(n >= self.warmup and n > 0 and stats["ready"])
        stats.update(active=active, alert=bool(active and stats["score"] < self.critical_value),
                     critical_value=self.critical_value,
                     conditional_per_step_alpha=self.alpha/self.window)
        return stats
