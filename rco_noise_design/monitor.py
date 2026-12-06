"""Three-scalar research monitor for cross-time gradient alignment.

This is a detector, not a complete optimizer. The caller owns the reference
EMA vector and its observation count. Detection must never reset that EMA.
No confidence level is implied by the empirically calibrated threshold.
"""
from __future__ import annotations

import math
from numbers import Integral
import numpy as np


class CrossTimeMonitor:
    """Observe one block without storing or modifying any gradient vector.

    Args:
        beta: Fixed decay of the caller's raw EMA. beta=0 disables detection.
        threshold: Alert when the leaky evidence exceeds this value strictly.
        warmup: Number of *past* gradients before evidence accumulation starts.
            Default matches probe.py: max(32, ceil(5/(1-beta))).

    Persistent mutable state consists only of C, V, and S (Python floats):
        C: signed cross-time signal estimate;
        V: EMA of squared prediction residuals;
        S: clipped, leaky positive evidence.

    Call observe(g, old_m, n) BEFORE incorporating g into raw EMA old_m,
    where n is the number of gradients already incorporated into old_m.
    Then the caller performs old_m <- beta*old_m+(1-beta)*g and n <- n+1.
    The monitor does not keep the count or check its continuity. Missing
    gradients should be skipped by the caller, including the count update.

    An alert resets S only; C and V continue their fixed recursions. Repairing
    an optimizer's executed step, maintaining its anchor/history proxy, and
    checking old-task retention are outside this monitor's scope.
    """

    __slots__ = ("beta", "threshold", "warmup", "C", "V", "S")

    def __init__(self, beta=0.9, threshold=2.5, warmup=None):
        if not math.isfinite(beta) or not 0 <= beta < 1:
            raise ValueError("beta must be finite and in [0,1)")
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        if warmup is None:
            warmup = max(32, math.ceil(5/(1-beta)))
        if not isinstance(warmup, Integral) or isinstance(warmup, bool) or warmup < 0:
            raise ValueError("warmup must be a nonnegative integer")
        self.beta = float(beta)
        self.threshold = float(threshold)
        self.warmup = int(warmup)
        self.C = 0.0
        self.V = 0.0
        self.S = 0.0

    @staticmethod
    def _validate(g, old_m, n):
        if not isinstance(n, Integral) or isinstance(n, bool) or n < 0:
            raise ValueError("n must be the nonnegative integer past-gradient count")
        if not isinstance(g, np.ndarray) or not isinstance(old_m, np.ndarray):
            raise TypeError("g and old_m must be NumPy arrays")
        if g.dtype not in (np.float32, np.float64) or old_m.dtype not in (np.float32, np.float64):
            raise TypeError("g and old_m must be float32 or float64")
        if g.shape != old_m.shape or g.size == 0:
            raise ValueError("g and old_m must have the same nonempty shape")
        if not np.all(np.isfinite(g)) or not np.all(np.isfinite(old_m)):
            raise FloatingPointError("g and old_m must be finite")

    def _mass(self, count):
        # Stable 1-beta**count, including beta close to one. Called only beta>0.
        return -math.expm1(count*math.log(self.beta))

    def observe(self, g, old_m, n):
        """Update scalar state and return scalar diagnostics; inputs are untouched.

        n=0: no alignment or score exists, and state stays unchanged.
        n=1: initialize C_2=g_2.T@g_1, with D=z=0 and no V update.
        n>=2: score with old C/V, optionally accumulate evidence, then update
        V and C. The numerical epsilon and clipping constants match probe.py.
        """
        self._validate(g, old_m, n)
        n = int(n)
        old_C, old_V = self.C, self.V
        result = {"ready": False, "active": False, "alert": False,
                  "ell": 0.0, "D": 0.0, "z": 0.0,
                  "C_before": old_C, "V_before": old_V,
                  "C_after": self.C, "V_after": self.V, "S_after": self.S}
        if self.beta == 0 or n == 0:
            return result

        inner = float(np.einsum("i,i->", g.reshape(-1), old_m.reshape(-1), dtype=np.float64))
        ell = inner/self._mass(n)
        if not math.isfinite(ell):
            raise FloatingPointError("gradient-momentum alignment overflow")
        result["ell"] = ell
        if n == 1:
            self.C = ell
            result["C_after"] = self.C
            return result

        D = old_C-ell
        z = float(np.clip(D/math.sqrt(old_V+1e-24), -2.0, 2.0))
        active = n >= self.warmup
        new_S = max(0.0, 0.5*self.S+z-0.25) if active else 0.0
        alert = active and new_S > self.threshold
        if alert:
            new_S = 0.0
        new_V = self.beta*old_V+(1-self.beta)*D*D
        gain = (1-self.beta*self.beta)/self._mass(n+1)
        new_C = old_C+gain*(ell-old_C)
        if not math.isfinite(new_C) or not math.isfinite(new_V):
            raise FloatingPointError("cross-time scalar state overflow")
        self.C, self.V, self.S = float(new_C), float(new_V), float(new_S)
        result.update(ready=True, active=active, alert=bool(alert), D=float(D), z=z,
                      C_after=self.C, V_after=self.V, S_after=self.S)
        return result

