"""Regulate initial modes locally and distribute first-order work across blocks."""
from pathlib import Path
import sys
import math
from collections import defaultdict
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_anchor_v240.optimizer import AnchorMetric
from matrix_allocation_v239.optimizer import allocate,WorkMetric


class JointMetric(AnchorMetric):
    """One parameter-only law with optional task boundaries.

    The initial direction penalty needs evidence of both a weakly identified
    incoming matrix and structured matrices in the same parameter group.
    """
    def __init__(self,params,lr=.1,*,ratio=1.6,limit=8.,work_window=.95,prior=80.,**kwargs):
        if not (ratio>0. and limit>=1. and 0.<=work_window<1. and
                all(math.isfinite(x) for x in (ratio,limit,work_window))):
            raise ValueError("invalid work control")
        super().__init__(params,lr,prior=prior,**kwargs)
        for cfg in self.param_groups:
            cfg.update(ratio=ratio,limit=limit,work_window=work_window)

    def invalidate(self):
        super().invalidate()
        self._structured = {}

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim<2:
            return
        s.update(value=p.new_zeros(()),budget=p.new_zeros(len(WorkMetric.names),dtype=torch.double))
        if "axis" in s:
            cfg = next(c for c in self.param_groups if any(q is p for q in c["params"]))
            if id(cfg) not in self._structured:
                self._structured[id(cfg)] = any(float(self.state[q]["score"])*cfg["prior"]>=1.
                                                for q in cfg["params"] if q.ndim>=2)
            if cfg["pull"]==0. or s.get("previous",False) or not self._structured[id(cfg)]:
                for name in ("axis","anchor","energy","combined"):
                    del s[name]

    def _kernel(self,active):
        groups = defaultdict(list)
        for p,cfg in active:
            groups[(p.device,id(cfg))].append(p)
        by_group = {id(cfg):cfg for _,cfg in active}
        for (_,index),params in groups.items():
            self._group(params,by_group[index])

    def _group(self,params,cfg):
        vectors,queue,past,present = [],[],[],[]
        for p in params:
            s = self.state[p]
            if p.ndim<2:
                vectors.append(p)
                continue
            g,w = p.grad.flatten(1),p.flatten(1)
            beta = cfg["beta"]
            s["m"].lerp_(g,1.-beta)
            h = torch.lerp(g,s["m"],beta)
            radius = math.sqrt(g.numel())*cfg["rms"]*(cfg["lr"]/cfg["base"])
            proposal,step,cost = self._local(w,g,h,radius,s,cfg)
            work = (-(g*step).sum()).clamp_min(0.)
            s["value"].lerp_(work,1.-cfg["work_window"])
            split = torch.stack((1.-s["scale"],s["scale"]))
            past.append(split*s["value"])
            present.append(split*work)
            queue.append((p,g,proposal,step,cost,radius))
        gain = 1.
        if queue:
            a,b = torch.stack(past).sum(0).unbind()
            u,v = torch.stack(present).sum(0).unbind()
            gain = allocate(a,b,cfg["ratio"],cfg["limit"])
            low,high = (gain<=1./cfg["limit"]).to(a),(gain>=cfg["limit"]).to(a)
            residual = (a*gain-cfg["ratio"]*b).abs()/(a+b).clamp_min(1.e-30)
            self.state[queue[0][0]]["budget"].add_(torch.stack([u,v,u*gain,gain,low,high,residual]).double())
        for p in vectors:
            s = self.state[p]
            f = cfg["vector_factor"] if s.get("previous",False) else 1.
            factor = s["scale"]+(1.-s["scale"])*gain
            p.add_(p.grad*s["scale"]*factor,alpha=-.6823278038280193*cfg["lr"]*f)
            s["audit"][0].add_(1.)
        for p,g,proposal,step,cost,radius in queue:
            s = self.state[p]
            w = p.flatten(1)
            factor = s["scale"]+(1.-s["scale"])*gain
            val = w+factor*step
            d = val-w
            work = -(d*g).sum()
            size = d.square().sum()
            grad = g.square().sum()
            uphill = (-work).clamp_min(0.)/(size*grad).sqrt().clamp_min(1.e-30)
            count = s["audit"][0]
            sign = 1.-2.*torch.floor(count/cfg["span"]).remainder(2.)
            s["contrast"].add_(d*sign)
            s["balance"].add_(sign)
            one = torch.ones_like(work)
            line = torch.stack([one,one*int("left" in s),proposal.square().sum(),size,
                                (proposal-d).square().sum(),work,(work<0.).to(g),cost,uphill,
                                (cost>0.).to(g),s["scale"],grad,one*radius**2,-(proposal*g).sum()])
            s["audit"].add_(line)
            p.copy_(val.view_as(p))

    @torch.no_grad()
    def finish_task(self):
        values = [s["budget"].cpu() for s in self.state.values() if "budget" in s]
        stats = super().finish_task()
        if values:
            vals = torch.stack(values).sum(0)
            if not torch.isfinite(vals).all():
                raise ArithmeticError("invalid work statistics")
            stats["allocation"] = dict(zip(WorkMetric.names,vals.tolist(),strict=True))
        return stats
