"""Finite-plane response costs and an auditable one-dimensional dual search."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"transfer_balance_v148"))
from planes import Axes


def interference(z, old):
    first = z.index_select(1, old).logsumexp(1)
    rest = z.index_fill(1,old,-torch.inf).logsumexp(1)
    return torch.nn.functional.softplus(first-rest)


def solve(h, cost, allow, mode):
    """Columns contain no action, positive turn and negative turn respectively."""
    assert h.shape == cost.shape == allow.shape and allow[:,0].all()
    assert np.isfinite(h).all() and np.isfinite(cost).all()
    assert (h[:,0]==0).all() and (cost[:,0]==0).all()
    valid = allow & (cost<=0) if mode=="local" else allow
    n = len(h)
    row = np.arange(n)
    def lagrange(lam):
        score = np.where(valid, h + lam*cost, np.inf)
        ix = score.argmin(1)
        return ix, float(h[row,ix].sum()), float(cost[row,ix].sum())
    ix, val, spent = lagrange(0.)
    lam = 0.
    if mode=="budget" and spent>0:
        lo, hi = 0., 1.
        for _ in range(100):
            ix, val, spent = lagrange(hi)
            if spent<=0:
                break
            lo, hi = hi, 2*hi
        assert spent<=0
        for _ in range(55):
            mid = (lo+hi)/2
            test, value, amount = lagrange(mid)
            if amount > 0:
                lo = mid
            else:
                hi, ix, val, spent = mid, test, value, amount
        lam = hi
    dual = val + lam*spent
    if val>0:
        ix = np.zeros(n,dtype=np.int64)
        val = spent = 0.
    assert mode=="raw" or spent<=0
    gap = max(0., val-dual)
    return ix, dict(objective=val, budget=spent, multiplier=lam, dual=dual,
                    gap=gap, gap_relative=gap/max(1.e-40,abs(dual)),
                    active=int((ix!=0).sum()), count=n)


class Budget:
    def __init__(self, params, d, angle, right, teacher, grad, competition):
        ax = self.axes = Axes(params, d, right)
        a = math.radians(angle)
        self.length = 2*math.sin(a/2)*ax.scale
        def values(z):
            even, odd = ax.components(z)
            even = (math.cos(a)-1)*even
            odd = math.sin(a)*odd
            return torch.stack([torch.zeros_like(even),even+odd,even-odd],axis=1).cpu().numpy()
        self.h, self.cost, self.allowed = values(teacher), values(competition), values(grad)<=0
        v = self.length.square().cpu().numpy()
        self.energy = np.stack([np.zeros_like(v),v,v],axis=1)
        self.half = math.sin(a/4)/math.sin(a/2)

    def choose(self, mode, kappa=0.):
        ix, facts = solve(self.h, self.cost+kappa*self.energy, self.allowed, mode)
        sign = torch.as_tensor(np.array([0.,1.,-1.])[ix],device=self.length.device)
        x = sign*self.length
        facts.update(kappa=kappa, energy=float(x@x))
        return x, facts
