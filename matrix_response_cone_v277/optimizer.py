"""Constrain the accumulated motion in the retained history metric."""
from pathlib import Path
import sys
import torch

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_split_v230.optimizer import solve,unit


def dot(x,y):
    return (x*y).sum()


def penalty(w,left,right,factor):
    return factor*(left@(left.T@w)+(w@right)@right.T)


def cone(p,y,g,r,cfg):
    """Projection of M^{-1}p onto two half-spaces in the M metric."""
    a,b = unit(g),unit(r)
    x,z = solve(a,cfg),solve(b,cfg)
    aa,bb = dot(x,a).clamp_min(1.e-25).sqrt(),dot(z,b).clamp_min(1.e-25).sqrt()
    t,s = dot(y,a)/aa,dot(y,b)/bb
    c = ((dot(x,b)+dot(z,a))/(2.*aa*bb)).clamp(-1.,1.)
    det = 1.-c.square()
    outside = (t>0.)|(s>0.)
    first = (t>0.) & (s<=c*t)
    second = (s>0.) & (t<=c*s) & ~first
    joint = outside & ~first & ~second
    ok = ~joint | (det>1.e-5)
    u = torch.where(joint,(t-c*s)/det.clamp_min(1.e-5),t*first).clamp_min(0.)/aa
    v = torch.where(joint,(s-c*t)/det.clamp_min(1.e-5),s*second).clamp_min(0.)/bb
    result = y-u*x-v*z
    return torch.where(ok,result,torch.zeros_like(p)),u,v,ok,joint


def checks(p,g,r,w,step,u,v,left,right,factor):
    """Backward errors and a same-state forward bound using a feasible witness."""
    a,b = unit(g),unit(r)
    d = w+step-w
    ga,gb = dot(d,a),dot(d,b)
    size = p.norm().clamp_min(1.e-20)
    c = 1.+dot(a,b)
    safe = c>1.e-5
    repair = (a+b)*(torch.maximum(ga,gb).clamp_min(0.)/c.clamp_min(1.e-5))
    witness = torch.where(safe,d-repair,torch.zeros_like(d))
    res = witness+penalty(witness,left,right,factor)-p+u*a+v*b
    beta = res.norm()
    slack = (-u*dot(witness,a)-v*dot(witness,b)).clamp_min(0.)
    bound = ((d-witness).norm()+.5*(beta+(beta.square()+4.*slack).sqrt()))/size
    primal = torch.maximum(dot(witness,a),dot(witness,b)).clamp_min(0.)/size
    quad = factor*((left.T@d).square().sum()+(d@right).square().sum())
    extra = 2.*dot(r,d).clamp_min(0.)
    peaks = torch.stack([ga.clamp_min(0.)/size,gb.clamp_min(0.)/size,primal,bound])
    return d,quad,extra,peaks


class ResponseMetric(AdaptiveMetric):
    cone_fields = ("count","risk","joint","fallback","change","energy","violation",
                   "max_uphill","max_outward","max_feasible","max_bound")

    def __init__(self,params,lr=.1,*,control=True,**kwargs):
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(control=control)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if s.get("coeffs") is not None:
            s["cone"] = p.new_zeros(len(self.cone_fields))

    def _local(self,w,g,h,radius,s,cfg):
        if not cfg["control"] or "cone" not in s:
            return super()._local(w,g,h,radius,s,cfg)
        p,d,cost = super()._local(w,g,h,radius,s,cfg)
        left,right = s["left"].to(w),s["right"].to(w)
        r = penalty(w-s["entry"],left,right,cfg["penalty"])
        y = solve(p,s["coeffs"])
        step,u,v,ok,joint = cone(p,y,g,r,s["coeffs"])
        a,e,f,peaks = checks(p,g,r,w,step,u,v,left,right,cfg["penalty"])
        rec = s["cone"]
        rec[:7].add_(torch.stack([torch.ones_like(e),v>0.,joint,~ok,(a-d).square().sum(),e,f]))
        rec[7:].copy_(torch.maximum(rec[7:],peaks))
        return p,step,cost

    @torch.no_grad()
    def finish_task(self):
        stats = []
        for cfg in self.param_groups:
            if not cfg["control"]:
                continue
            for p in cfg["params"]:
                s = self.state[p]
                if "cone" not in s:
                    continue
                d = p.flatten(1)-s["entry"]
                e = cfg["penalty"]*((s["left"].to(d).T@d).square().sum()+
                                    (d@s["right"].to(d)).square().sum())
                stats.append([*s["cone"].tolist(),float(e)])
        info = super().finish_task()
        info.update(cone=stats,cone_fields=[*self.cone_fields,"final"])
        return info
