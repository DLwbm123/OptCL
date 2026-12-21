"""Confidence-weighted dual averaging for incoming weakly structured blocks."""
from pathlib import Path
import sys
import math
import torch

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_anchor_v240.optimizer import LocalMetric,insensitive,descent


def leader(a,e,radius,noise):
    norm = torch.linalg.vector_norm(a)
    threshold = noise*e.sqrt()
    factor = radius/torch.maximum(norm,threshold).clamp_min(1.e-20)
    return -a*factor,norm,threshold


class DualMetric(LocalMetric):
    """Use the same eligibility rule across networks and losses."""
    names = ["index","gate","boundary","corrections","change_sq","work","init",
             "norm","common","gradient_ratio"]

    def __init__(self,params,lr=.1,*,weight=1.,window=.95,threshold=.002,
                 size=.8,noise=2.5,tracking=.2,**kwargs):
        if not (0.<=weight<=1. and 0.<=window<1. and 0.<tracking<=1. and
                all(math.isfinite(x) and x>0 for x in (threshold,size,noise))):
            raise ValueError("invalid dual averaging rule")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            if not cfg["guard"]:
                raise ValueError("descent constraint required")
            cfg.update(weight=weight,window=window,threshold=threshold,
                       size=size,noise=noise,tracking=tracking)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim>=2 and p.size(0)>1 and "previous" not in s and float(s["scale"])>.5:
            s.update(total=torch.zeros_like(s["entry"]),energy=p.new_zeros(()),
                     combined=p.new_zeros(()),mass=p.new_zeros(()),dual=p.new_zeros(5))

    def _local(self,w,g,h,radius,s,cfg):
        proposal,y,cost = super()._local(w,g,h,radius,s,cfg)
        if "total" not in s or cfg["weight"]==0.:
            return proposal,y,cost
        gamma = 1.-cfg["window"]
        s["combined"].lerp_(g.sum(0).square().sum(),gamma)
        s["mass"].lerp_(g.square().sum(),gamma)
        q = insensitive(s["combined"],s["mass"],cfg["threshold"])
        gate = cfg["weight"]*q*(2.*s["scale"]-1.).square()
        d = g-g.mean(0,keepdim=True)
        s["total"].add_(d)
        s["energy"].add_(d.square().sum())
        z,n,b = leader(s["total"],s["energy"],cfg["size"]*math.sqrt(g.size(0)),cfg["noise"])
        rate = min(1.,cfg["tracking"]*cfg["lr"]/cfg["base"])
        update = torch.lerp(y,rate*(z-w),gate)
        actual,dual = descent(update,g,None)
        s["dual"].add_(torch.stack([gate,(n>=b).to(g),(dual>0.).to(g),
                                    (actual-y).square().sum(),-(actual*g).sum()]))
        return proposal,actual,cost

    @torch.no_grad()
    def finish_task(self):
        records = []
        index = -1
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s = self.state.get(p,{})
                if "audit" not in s or p.ndim<2:
                    continue
                index += 1
                if "total" not in s:
                    continue
                w = p.flatten(1)
                norm = torch.linalg.vector_norm
                records.append(torch.stack([p.new_tensor(float(index)),*s["dual"].unbind(),
                                            norm(s["entry"]),norm(w),
                                            norm(w.mean(0))*math.sqrt(w.size(0)),
                                            norm(s["total"])/s["energy"].sqrt().clamp_min(1.e-20)]))
        stats = super().finish_task()
        if records:
            records = torch.stack(records)
            if not torch.isfinite(records).all():
                raise ArithmeticError("invalid dual statistics")
            stats.update(dual=records.tolist(),dual_columns=list(self.names))
        return stats
