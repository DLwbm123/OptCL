"""Deletion diagnostics for the readout only, with a frozen ridge strength."""
import torch
from torch.nn import functional as F


def deleted(h,y,history=None):
    u = F.normalize(h.double(),dim=1)
    k = int(history.active)+10 if history is not None else 10
    z = F.one_hot(y,k).double()
    gram,rhs,num = u.T@u,u.T@z,z.sum(0)
    if history is not None:
        gram += history.gram
        rhs += history.rhs[:,:k]
        num += history.counts[:k]
    n = num.sum()
    mu = rhs.sum(1)/n
    gram -= n*torch.outer(mu,mu)
    rho = (gram.trace()/gram.size(0)).clamp_min(1.e-14)
    gram.diagonal().add_(rho)
    l = torch.linalg.cholesky(gram)
    w = torch.cholesky_solve(rhs-torch.outer(mu,num),l)
    centered = u-mu
    influence = torch.linalg.solve_triangular(l,centered.T,upper=False)
    leverage = 1/n + influence.square().sum(0)
    assert (leverage<1.).all()
    pred = centered@w + num/n
    return (pred-leverage[:,None]*z)/(1.-leverage[:,None]),leverage,rho


def measure(x,y,readout):
    z,leverage,_ = deleted(x,y,readout)
    acc = int((z.argmax(1)==y).sum())
    within = int((z[:,-10:].argmax(1)==(y%10)).sum())
    return dict(correct=acc,within=within,leverage=float(leverage.mean()))
