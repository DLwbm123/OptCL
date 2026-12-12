"""Solve a coupled shared-motion / readout-transfer problem."""
from itertools import product
import numpy as np
import torch


def box_minimum(k, g):
    """Tiny exact active-face solver for (1-a)' K (1-a) + a' (G-K) a."""
    k = np.asarray(k, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    q = k.sum(1)
    scalar = np.clip(k.sum()/max(1.e-20, g.sum()), 0., 1.)

    def loss(a):
        return k.sum() + a @ (g @ a - 2*q)

    best = np.full(len(k), scalar)
    baseline = loss(best)
    best_val = baseline
    for status in product((-1, 0, 1), repeat=len(k)):
        a = np.array(status, dtype=float)
        free = a < 0
        a[free] = 0
        if free.any():
            rhs = (q-g@a)[free]
            a[free] = np.linalg.lstsq(g[np.ix_(free, free)], rhs, rcond=1.e-12)[0]
        if min(a) < -1.e-10 or max(a) > 1.+1.e-10:
            continue
        candidate = a.clip(0, 1)
        val = loss(candidate)
        if val < best_val:
            best_val, best = val, candidate
    grad = (g @ best - q) / max(np.linalg.norm(g), 1.e-20)
    error = np.linalg.norm(best-(best-grad).clip(0, 1))
    assert error < 1.e-6
    return best, dict(scalar=float(scalar), base=float(baseline), loss=float(best_val),
                      kkt=float(error), a=best.tolist())


def gram(x, y):
    return x.flatten(1) @ y.flatten(1).T


def allocate(features, fc, budget, arm, historic_rows=None):
    # Column order: last, middle, first residual groups.
    rows = torch.stack([f-g for f, g in zip(features[1:], features[:-1])])
    current = rows @ fc[-10:].T
    centered = (current-current.mean(-1, keepdim=True)).double()
    d = centered - centered.mean(1, keepdim=True)
    rhs = budget.design.T @ d.transpose(0, 1).flatten(1)
    coeff = torch.cholesky_solve(rhs, budget.factor)
    residual = d - (budget.design @ coeff).reshape(len(budget.x), 3, 10).transpose(0, 1)
    k = gram(centered, residual)
    k = (k + k.T)/2
    g = gram(centered, centered)
    trace = getattr(budget,"trace_objective",False)
    if trace:
        # Retain only three small Gram matrices and a scalar. The future
        # counterfactual analysis has no control path back to the allocator.
        target_gram = g.clone()
    if arm == "memory" and len(fc) > 10:
        prior = rows if historic_rows is None else historic_rows
        old = (prior @ fc[:-10].T).reshape(3, len(budget.x), -1, 10)
        old = (old-old.mean(-1, keepdim=True)).double()
        g += gram(old, old)/old.size(2)
    if arm == "diagonal":
        k = torch.diag(k.diagonal())
        g = torch.diag(g.diagonal())
    a, report = box_minimum(k.cpu().numpy(), g.cpu().numpy())
    if trace:
        report["geometry"] = dict(k=k.tolist(),g=g.tolist(),target=target_gram.tolist(),
                                  radius_sq=float(residual.sum(0).square().sum()))
    expected = features[0] + sum(float(c)*r for c, r in zip(a, rows.unbind()))
    return a, expected, report
