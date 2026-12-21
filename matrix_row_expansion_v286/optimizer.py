"""Curb the expansion of large centered rows in reused parameters."""
from pathlib import Path
import math
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric


def centered(x):
    return x-x.mean(0,keepdim=True)


def limits(v):
    return torch.maximum(v.norm(dim=1,keepdim=True),v.norm()/math.sqrt(v.size(0)))


def outside(x,r):
    n = x.norm(dim=1,keepdim=True)
    return x*((n-r).clamp_min(0.)/n.clamp_min(1.e-30))


def solve(w,g,target,strength,steps,tol):
    """Minimize a smooth, strongly convex objective in the descent half-space."""
    q = g.double()
    normal = q/q.norm().clamp_min(1.e-30)
    v = centered(w.double())
    r = limits(v)
    def project(x):
        return x-normal*(x*normal).sum().clamp_min(0.)
    d = project(target.double())
    size = d.norm().clamp_min(1.e-25)
    rate = 2./(strength+2.)
    def prox(x):
        grad = x-d+strength*centered(outside(v+centered(x),r))
        return project(x-rate*grad)
    x=d
    for _ in range(steps):
        x=prox(x)
    written = (w+x.to(w))-w
    error = ((x-prox(x)).norm()/rate+(written.double()-x).norm())/size
    safe = torch.isfinite(x).all() & (error<=tol)
    accepted = torch.where(safe,x.to(w),target)
    y=((w+accepted)-w).double()
    base=outside(v+centered(d),r).norm()
    final=outside(v+centered(y),r).norm()
    change=(y-d).norm()
    up=(y*normal).sum().clamp_min(0.)/size
    excess=((change.square()+strength*final.square()-strength*base.square())
            /size.square()).clamp_min(0.)
    vals=torch.stack([torch.ones_like(up),safe,base>size*1.e-7,base.square(),
                      final.square(),change.square(),d.square().sum(),y.square().sum(),
                      -(q*d).sum(),-(q*y).sum(),torch.where(safe,error,0.),up,
                      torch.where(safe,excess,0.)])
    return accepted,vals.to(w)


def imbalance(w):
    t=centered(w.double())
    return float(t.norm(dim=1).max()*math.sqrt(t.size(0))/t.norm().clamp_min(1.e-24))


class ExpansionMetric(AdaptiveMetric):
    names_expand=("count","accepted","active","before","after","change","old_sq",
                  "new_sq","old_work","new_work","peak_error","peak_uphill","peak_excess")

    def __init__(self,params,lr=.1,*,stiffness=4.,steps_inner=26,inner_tolerance=.001,**kwargs):
        if not (0.<=stiffness<math.inf and type(steps_inner) is int and 0<=steps_inner<=64
                and 0.<inner_tolerance<1.):
            raise ValueError("invalid expansion penalty")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(stiffness=stiffness,steps_inner=steps_inner,inner_tolerance=inner_tolerance)

    @torch.no_grad()
    def _prepare(self,p):
        s=self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim<2 or p.size(0)<3 or p.numel()//p.size(0)<2:
            return
        cfg=next(c for c in self.param_groups if any(q is p for q in c["params"]))
        if cfg["stiffness"] and "previous" not in s and float(s["scale"])>.5:
            s["measure"]=p.new_zeros(2)
        if cfg["stiffness"] and s.get("symmetric",False):
            s["record"]=p.new_zeros(len(self.names_expand))

    def _local(self,w,g,h,radius,s,cfg):
        p,d,cost=super()._local(w,g,h,radius,s,cfg)
        if "measure" in s:
            s["measure"].add_(torch.stack([g.sum(0).square().sum(),g.square().sum()]))
        if "record" not in s:
            return p,d,cost
        y,x=solve(w,g,d,cfg["stiffness"],cfg["steps_inner"],cfg["inner_tolerance"])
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
                    seen.append([i,a,b,int(on)])
                    if on:
                        keep.append(p)
                if "record" in s:
                    stats.append([i,imbalance(s["entry"]),imbalance(p.flatten(1)),
                                  *s["record"].tolist()])
                    keep.append(p)
        info=super().finish_task()
        for p in keep:
            self.state[p]["symmetric"]=True
        info.update(observed=seen,expansion=stats,expand_fields=["index","initial","final",
                                                               *self.names_expand])
        return info
