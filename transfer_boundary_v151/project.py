"""Project chord coordinates without a parameter-space Jacobian or Hessian."""
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"transfer_pressure_v150"))
from budget import Budget


def halfspace(direction, absolute=None, offset=0.):
    """Normalize one convex restriction a'x + b'|x| <= h, with b,h nonnegative."""
    a = np.asarray(direction, dtype=np.float64)
    b = np.zeros_like(a) if absolute is None else np.asarray(absolute, dtype=np.float64)
    assert np.isfinite(a).all() and np.isfinite(b).all() and (b>=0).all()
    assert math.isfinite(offset) and offset >= 0
    n = np.linalg.norm(np.abs(a)+b)
    return a/(n or 1.), b/(n or 1.), offset/(n or 1.)


def project(center, cap, rows):
    """Small nonnegative dual. Box-constrained primal minimizer via soft threshold."""
    a, b, h = (np.asarray(v) for v in zip(*rows))
    assert np.all(cap>=0) and np.isfinite(cap).all() and np.isfinite(center).all()
    def evaluate(lam):
        z = center - lam@a
        v = np.sign(z)*np.clip(np.abs(z)-lam@b, 0., cap)
        slack = h - a@v - b@np.abs(v)
        lower = .5*((v-center)@(v-center)) - lam@slack
        return v, slack, lower
    def objective(lam):
        _, slack, lower = evaluate(lam)
        return -lower, slack
    opt = minimize(objective, np.zeros(len(rows)), method="L-BFGS-B", jac=True,
                   bounds=[(0,None)]*len(rows),
                   options=dict(maxiter=400, gtol=1.e-11, ftol=1.e-15, maxls=60))
    v, slack, lower = evaluate(opt.x)
    loss = .5*((v-center)@(v-center))
    err = max(0.,float(-slack.min()))
    return v, dict(error=err, primal=float(loss), dual=float(lower), iterations=int(opt.nit),
                   gap=float(loss-lower), converged=bool(opt.success))


def envelope(axes, gradient, degrees):
    """For all |angle|<=degrees, this convex expression upper-bounds g dot d(x)."""
    even, odd = axes.components(gradient)
    scale = axes.scale.masked_fill(axes.scale==0, 1.)
    half = math.radians(degrees)/2
    lin = odd/scale
    penalty = ((-even).clamp_min(0)*math.sin(half) + odd.abs()*(1.-math.cos(half)))/scale
    return halfspace(lin.cpu().numpy(), penalty.cpu().numpy())


def new_cut(residual, normal, x):
    """Tangent of the measured violation, relaxed just enough to include the origin."""
    h = float(normal@x)
    if h <= 0. or residual <= 0. or np.linalg.norm(normal)==0:
        return None
    return halfspace(normal, offset=max(0., h-residual))


def values(logits, labels):
    right = labels[:,None]
    truth = logits.gather(1, right).flatten()
    margin = truth - logits.scatter(1, right, -torch.inf).max(1).values
    ok = logits.argmax(1)==labels
    ce = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    return margin, ok, ce


def violation(margin, ref_margin, correct, fraction):
    return (fraction*ref_margin - margin).clamp_min(0.)*correct


def breakdown(margin, ok, before, was_ok, fraction):
    drop = violation(margin, before, was_ok, fraction)
    return dict(n=len(ok), baseline=int(was_ok.sum()), tie=int((was_ok & (before==0)).sum()),
                bad=int((drop>0).sum()), lost=int((was_ok & ~ok).sum()),
                won=int((~was_ok & ok).sum()), rms=float(drop.double().square().mean().sqrt()),
                worst=float(drop.max()), mean=float(margin.double().mean()))
