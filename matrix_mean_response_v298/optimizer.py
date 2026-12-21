"""Change the response to a uniform input only in the gradient-orthogonal space."""
from pathlib import Path
import math
import sys
import torch
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric


def common(x):
    v = x.sum(1) / math.sqrt(x.size(1))
    return v - v.mean()


def adjoint(y, n):
    return ((y-y.mean()) / math.sqrt(n))[:, None].expand(-1, n)


def solve(w, g, step, ridge, fraction, rounds, tolerance):
    """Bound the closest correction to an isotropic response on one input axis."""
    x, grad, d = w.double(), g.double(), step.double()
    normal = grad / grad.norm().clamp_min(1.e-30)
    n = x.size(1)

    def tangent(y):
        return y - normal * (normal*y).sum()

    def pull(y):
        return tangent(adjoint(y, n))

    magnitude = d.norm()
    size = magnitude.clamp_min(1.e-25)
    cap = magnitude * fraction
    u = x+d
    response = common(u)
    limit = (u-u.mean(0, keepdim=True)).norm() / math.sqrt(n)
    h = response * (1.-limit/response.norm().clamp_min(1.e-30)).clamp_min(0.)
    b = common(normal)
    axis = b / b.norm().clamp_min(1.e-30)
    slow = (h*axis).sum() * axis
    fast = h - slow
    eig = (1.-b.square().sum()).clamp_min(0.)
    p, q = fast.square().sum(), eig*slow.square().sum()
    lo = p.new_full((), ridge)
    hi = lo + (p+q).sqrt()/cap.clamp_min(1.e-30)
    for _ in range(rounds):
        trial = (hi+lo)*.5
        power = p/(1.+trial).square() + q/(eig+trial).square()
        small = power <= cap.square()
        hi = torch.where(small, trial, hi)
        lo = torch.where(small, lo, trial)
    change = -pull(fast/(1.+hi) + slow/(eig+hi))
    change = torch.where(magnitude > 0., change, 0.)
    eta = 2./(1.+2.*ridge)
    nxt = tangent(change - eta*(ridge*change + adjoint(h+common(change), n)))
    nxt = nxt * (cap/nxt.norm().clamp_min(1.e-30)).clamp_max(1.)
    candidate = (d+change).to(w)
    actual = ((w+candidate)-w).double()
    err = ((change-nxt).norm()/(eta*ridge)+(actual-d-change).norm())/size
    passed = torch.isfinite(err) & (err <= tolerance)
    written = torch.where(passed, candidate, step)
    y = ((w+written)-w).double()
    realized = y-d
    denom = size.square()
    misfit = common(realized)+h
    cost = misfit.square().sum()+ridge*realized.square().sum()
    gain = (h.square().sum()-cost) / denom
    extra = (-gain).clamp_min(0.)
    work = (normal*realized).sum().abs()/size
    uphill = (normal*y).sum().clamp_min(0.)/size
    ratio = realized.norm()/size
    baseline = (response.norm()-limit).clamp_min(0.)
    end = (common(x+y).norm()-limit).clamp_min(0.)
    stats = torch.stack([torch.ones_like(work), passed, baseline>1.e-6*size,
                         (magnitude>0.) & (change.norm()>=.999*cap), baseline, end, ratio,
                         b.square().sum(), -(grad*d).sum(), -(grad*y).sum(),
                         h.norm()/size, torch.where(passed, err, 0.),
                         work, uphill, ratio, torch.where(passed, extra, 0.)])
    return written, stats.to(w)


def alignment(w):
    x=w.double()
    return float(math.sqrt(x.size(1))*common(x).norm() /
                 (x-x.mean(0, keepdim=True)).norm().clamp_min(1.e-30))


class ResponseMetric(AdaptiveMetric):
    fields = ("steps","accepted","active","cap","before","after","distance","overlap",
              "old_work","new_work","peak_request","peak_bound","peak_work",
              "peak_uphill","peak_move","peak_cost")

    def __init__(self, params, lr=.1, *, ridge=.25, radius_fraction=.5,
                 rounds=32, tol=.001, **kwargs):
        if not (0.<ridge<math.inf and 0.<=radius_fraction<=1. and
                type(rounds) is int and 0<=rounds<=64 and 0.<tol<1.):
            raise ValueError("invalid trust parameters")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(ridge=ridge,radius_fraction=radius_fraction,rounds=rounds,tol=tol)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim<2 or p.size(0)<3 or p.numel()//p.size(0)<2:
            return
        cfg=next(c for c in self.param_groups if any(q is p for q in c["params"]))
        if cfg["radius_fraction"] and "previous" not in s and float(s["scale"])>.5:
            s["measure"]=p.new_zeros(2)
        if cfg["radius_fraction"] and s.get("symmetric",False):
            s["record"]=p.new_zeros(len(self.fields))

    def _local(self,w,g,h,radius,s,cfg):
        p,d,cost=super()._local(w,g,h,radius,s,cfg)
        if "measure" in s:
            s["measure"].add_(torch.stack([g.sum(0).square().sum(),g.square().sum()]))
        if "record" not in s:
            return p,d,cost
        y,x=solve(w,g,d,cfg["ridge"],cfg["radius_fraction"],cfg["rounds"],cfg["tol"])
        z=s["record"]
        z[:10].add_(x[:10])
        z[10:].copy_(torch.maximum(z[10:],x[10:]))
        return p,y,cost

    @torch.no_grad()
    def finish_task(self):
        keep,seen,stats=[],[],[]
        i=-1
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s=self.state[p]
                if "audit" not in s or p.ndim<2:
                    continue
                i+=1
                if "measure" in s:
                    a,b=s["measure"].tolist()
                    on=b>0. and a<=cfg["threshold"]*b
                    if on:
                        keep.append(p)
                    seen.append([i,a,b,int(on)])
                if "record" in s:
                    stats.append([i,alignment(s["entry"]),alignment(p.flatten(1)),
                                  *s["record"].tolist()])
                    keep.append(p)
        data=super().finish_task()
        for p in keep:
            self.state[p]["symmetric"]=True
        data.update(observed=seen,response_control=stats,
                    control_fields=["index","initial","final",*self.fields])
        return data
