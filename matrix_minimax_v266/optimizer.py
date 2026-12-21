"""Minimax direction with matched work and length in the gradient complement."""
from pathlib import Path
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_anchor_v240.optimizer import LocalMetric,unit
from matrix_split_v230.optimizer import SplitMetric


def middle(p,d,g):
    n = unit(g)
    a = (n*d).sum()
    parallel = n*a
    u = d-parallel
    u = u-(u*n).sum()*n
    v = p-(p*n).sum()*n
    v = v-(v*n).sum()*n
    width = u.norm()
    left = u/width.clamp_min(1.e-25)
    right = v/v.norm().clamp_min(1.e-25)
    ctr = left+right
    length = ctr.norm()
    feasible = (width>1.e-5*d.norm())&(v.norm()>1.e-5*p.norm())&(length>1.e-3)
    y = parallel+ctr*(width/length.clamp_min(1.e-25))
    return torch.where(feasible,y,d),feasible,left,right,width,length


class MinimaxMetric(LocalMetric):
    fields = ["count","fallback","cosine_sum","motion_sq","change_sq","max_length",
              "max_work","max_optimality","max_balance"]

    def __init__(self,params,lr=.1,*,center=True,**kwargs):
        SplitMetric.__init__(self,params,lr,**kwargs)
        for cfg in self.param_groups:
            if not cfg["guard"]:
                raise ValueError("requires the gradient halfspace")
            cfg.update(center=center)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if "left" in s:
            s["diagnostics"] = p.new_zeros(len(self.fields))

    def _local(self,w,g,h,radius,s,cfg):
        p,d,cost = super()._local(w,g,h,radius,s,cfg)
        if not cfg["center"] or s["coeffs"] is None:
            return p,d,cost
        x,valid,u,v,r,m = middle(p,d,g)
        actual = (w+x)-w
        a,b = (actual*u).sum(),(actual*v).sum()
        scale = p.norm().clamp_min(1.e-20)
        goal = .5*r*m
        gap = (goal-torch.minimum(a,b)).abs()*valid/scale
        balance = (a-b).abs()*valid/scale
        length = (actual.norm()-d.norm()).abs()/scale
        work = ((actual-d)*g).sum().abs()/(scale*g.norm()).clamp_min(1.e-25)
        line = s["diagnostics"]
        line[:5].add_(torch.stack([torch.ones_like(r),(~valid).to(w),(u*v).sum()*valid,
                                   actual.square().sum(),(actual-d).square().sum()]))
        line[5:].copy_(torch.maximum(line[5:],torch.stack([length,work,gap,balance])))
        return p,x,cost

    @torch.no_grad()
    def finish_task(self):
        checks = [s["diagnostics"] for s in self.state.values() if "diagnostics" in s]
        stats = super().finish_task()
        if checks:
            values = torch.stack(checks).double()
            if not torch.isfinite(values).all():
                raise ArithmeticError("nonfinite minimax quantities")
            stats.update(center=values.tolist(),center_fields=list(self.fields))
        return stats
