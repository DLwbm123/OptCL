"""Metric projections for signed history. Inputs are flat vectors, not models or samples."""
import itertools
import numpy as np
import torch


def unit(x):
    return x/x.norm().clamp_min(1e-20)


def normalized(x):
    return x/x.norm(dim=1, keepdim=True).clamp_min(1e-20)


def scales(params, displacement):
    return torch.cat([z.norm().expand_as(z)
                      for z in displacement.split([p.numel() for p in params])])


def active_set(gram, rhs):
    """Project using the dual of a <=4-row homogeneous cone, including rank defects."""
    best = None
    for k in range(len(rhs)+1):
        for faces in itertools.combinations(range(len(rhs)),k):
            chosen = list(faces)
            lam = np.zeros_like(rhs)
            if chosen:
                part = gram[np.ix_(chosen,chosen)]
                lam[chosen] = np.linalg.lstsq(part,rhs[chosen],rcond=1.e-10)[0]
            slack = gram @ lam-rhs
            residual = max(0.,-lam.min(),-slack.min(),np.max(np.abs(slack*lam)))
            if best is None or residual<best[0]:
                best=(residual,lam)
            if residual<1.e-10:
                return lam,residual
    if not best[0] < 1.e-6:
        raise ArithmeticError("ill-conditioned projection")
    return best[1],best[0]


def project(b,hist,normal):
    """Minimize ||p-b|| subject to normal.p=0 and hist.p<=0."""
    q = unit(normal)
    y = b - torch.dot(q,b)*q
    h = normalized(hist - (hist@q)[:,None]*q)
    # Small Gram solve. FP64 products avoid false active sets on correlated rows.
    hd = h.double()
    gram = (hd@hd.T).cpu().numpy()
    rhs = (hd@y.double()).cpu().numpy()
    lam,kkt = active_set(gram,rhs)
    p = y - (torch.as_tensor(lam,device=y.device)@hd).to(y.dtype)
    primal = max(0.,float((hist@p).max()),abs(float(q@p)))
    orth = abs(float((b-p)@p))
    assert primal < 2e-5 and orth < 2e-5 and float(p.norm()) <= float(b.norm())+2.e-5
    return p,dict(kkt=float(kkt),feasibility=primal,orthogonal=orth,
                  length=float(p.norm()),active=int((lam>1e-8).sum()))


def construct(params, n, full, origin, history, energy, gradient, cfg):
    d = full-origin
    scale = scales(params,d)
    mask = torch.zeros_like(d)
    mask[:n] = 1
    ds,dc = mask*d,(1-mask)*d
    safe = scale.clamp_min(1e-20)
    normal = unit(ds/safe)
    radius = cfg["rollback"]*float((ds/safe).norm())
    anchor = full-cfg["rollback"]*ds
    base = anchor-origin
    h = normalized(history*scale)
    # Quadratic cost ablations retain the orientation of each residual at the anchor.
    quad = h*torch.sign(history@base)[:,None]
    proxy = normalized(energy*scale)*torch.sign(energy@base)[:,None]
    b = unit(-gradient*scale)
    y = b-(b@normal)*normal
    local = unit(b*(1-mask))
    assert radius>0 and float(b.norm())>0.99
    moves = {"raw":y}
    checks = {}
    for key,rows in (("direction",h),("energy",proxy),("unsigned",quad)):
        moves[key],checks[key] = project(b,rows,normal)
    z,checks["fixed"] = project(local[n:],normalized(h[:,n:]),torch.zeros_like(dc[n:]))
    moves["fixed"] = torch.cat((torch.zeros_like(ds[:n]),z))
    moves = {k:v*scale*radius for k,v in moves.items()}
    assert not torch.count_nonzero(moves["fixed"][:n])
    probes = dict(earlier=ds,later=dc,recovery=scale*y*radius/cfg["rollback"],
                  local=scale*local*radius/cfg["rollback"])
    return anchor,moves,checks,{k:v*cfg["probe_ratio"] for k,v in probes.items()}


def predict(point,origin,history,energy):
    x=point-origin
    signed=history@x
    return dict(signed=float(signed.mean()),unsigned=float(signed.square().sum()),
                energy=float((energy@x).square().sum()))
