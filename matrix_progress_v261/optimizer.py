"""Increase descent by a feasible amount at fixed historical metric energy."""
from pathlib import Path
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_anchor_v240.optimizer import LocalMetric,soften
from matrix_split_v230.optimizer import SplitMetric,solve


def rotate(p,g,coeffs,fraction):
    y,n = solve(p,coeffs),solve(g,coeffs)
    dot = (g*y).sum()
    q = (g*n).sum().clamp_min(1.e-30)
    pos = dot.clamp_min(0.)
    ref = y-n*(pos/q)
    w = (-dot).clamp_min(0.)
    budget = (p*ref).sum().clamp_min(0.)
    limit = (q*budget).sqrt()
    raw = (-(g*p).sum()).clamp_min(0.)
    extra = (torch.minimum(raw,limit)-w).clamp_min(0.)
    target = w+fraction*extra
    den = (q*budget-w.square()).clamp_min(0.)
    numer = (q*budget-target.square()).clamp_min(0.)
    scale = (numer/den.clamp_min(1.e-30)).clamp(0.,1.).sqrt()
    active = (target>w)&(den>1.e-30)
    # Scale the gradient-orthogonal component and set the required parallel part.
    x = scale*ref+n*((scale*w-target)/q)
    return torch.where(active,x,ref),ref,pos,q,w,budget,limit,raw,target,active


def energy(z,l,r,weight):
    return z.square().sum()+weight*((l.T@z).square().sum()+(z@r).square().sum())


class ProgressMetric(LocalMetric):
    fields = ["count","rotated","proposal","reference","feasible","target","actual",
              "energy","used","change","max_gap","max_shortfall"]

    def __init__(self,params,lr=.1,*,fraction=.5,**kwargs):
        if not 0.<=fraction<=1.:
            raise ValueError("invalid interpolation")
        SplitMetric.__init__(self,params,lr,**kwargs)
        for cfg in self.param_groups:
            if not cfg["guard"]:
                raise ValueError("requires a halfspace")
            cfg.update(fraction=fraction)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if "left" in s:
            s.update(progress=p.new_zeros(len(self.fields)),l=s["left"].to(p),r=s["right"].to(p))

    def _local(self,w,g,h,radius,s,cfg):
        if s["coeffs"] is None:
            return super()._local(w,g,h,radius,s,cfg)
        p = -radius*s["scale"]*soften(h,cfg["iterations"])
        x,baseline,cost,q,work,budget,limit,raw,target,active = rotate(p,g,s["coeffs"],cfg["fraction"])
        actual = (w+x)-w
        used = energy(actual,s["l"],s["r"],cfg["penalty"])
        new_work = -(actual*g).sum()
        record = s["progress"]
        record[:10].add_(torch.stack([torch.ones_like(work),active.to(work),raw,work,limit,target,
                                      new_work,budget,used,(actual-baseline).square().sum()]))
        mismatch = (used-budget).abs()/p.square().sum().clamp_min(1.e-28)
        short = (target-new_work).clamp_min(0.)/(p.norm()*g.norm()).clamp_min(1.e-28)
        record[10:].copy_(torch.maximum(record[10:],torch.stack([mismatch,short])))
        return p,x,cost

    @torch.no_grad()
    def finish_task(self):
        rows = [s["progress"] for s in self.state.values() if "progress" in s]
        data = super().finish_task()
        if rows:
            values = torch.stack(rows)
            if not torch.isfinite(values).all():
                raise ArithmeticError("invalid progress statistics")
            data.update(progress=values.tolist(),progress_fields=list(self.fields))
        return data
