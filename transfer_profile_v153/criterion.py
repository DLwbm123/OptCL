"""Eliminate a shared old-vs-rest intercept in the auxiliary decision objective only."""
import numpy as np
import torch
from torch.nn import functional as F


def gap(z,old):
    return z.index_select(1,old).logsumexp(1)-z.index_fill(1,old,-torch.inf).logsumexp(1)


def intercept(g):
    """Solve mean sigmoid(g+b)=1/2. The exact minimizer lies in [-max g,-min g]."""
    g = np.asarray(g, dtype=np.float64)
    assert g.ndim==1 and len(g)>0 and np.isfinite(g).all()
    lo,hi = -g.max(), -g.min()
    for _ in range(64):
        mid = .5*(lo+hi)
        if np.mean(np.tanh((g+mid)*.5))>0:
            hi = mid
        else:
            lo = mid
    b = .5*(lo+hi)
    err = .5*float(np.abs(np.tanh(.5*(g+b)).mean()))
    return float(b),err


def terms(z,y,q,old,b):
    """Per-item losses. q is a teacher conditional probability, not a full vocabulary."""
    u = z.index_select(1,old)
    v = z.index_fill(1,old,-torch.inf)
    g = u.logsumexp(1)-v.logsumexp(1)
    teacher = -(u.log_softmax(1)*q).sum(1)
    target = F.cross_entropy(v,y,reduction="none")
    inside = .5*(teacher + target)
    shared = inside + .5*(F.softplus(g+b)+F.softplus(-g-b))
    return dict(teacher=teacher+F.softplus(-g),current=target+F.softplus(g),
                inside=inside,profile=shared)
