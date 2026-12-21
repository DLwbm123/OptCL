"""Bound the solution of a conic proximal problem under omitted PSD history."""
from pathlib import Path
import sys
import math
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_anchor_v240.optimizer import LocalMetric
from matrix_split_v230.optimizer import SplitMetric,sketch,soften,factors,solve


def interval(old,recent,retained):
    """Bound both ends of the *signed* residual, including stored precision."""
    z = torch.cat((old,recent,retained),dim=1).double()
    r = torch.linalg.qr(z,mode="r").R
    k = retained.size(1)
    s = r[:,:-k]@r[:,:-k].T-r[:,-k:]@r[:,-k:].T
    values = torch.linalg.eigvalsh(s)
    return max(0.,-float(values[0])),max(0.,float(values[-1]))


def envelope(weight,minus,plus):
    lower = 1.-weight*minus
    if not 0.<lower<=1. or not 0.<=plus<math.inf:
        raise ArithmeticError("invalid lower metric")
    width = weight*(minus+plus)
    return lower,width/(lower+width)


def candidate(p,g,coeffs,b):
    y = solve(p,coeffs)/b
    v = solve(g,coeffs)/b
    cost = (g*y).sum().clamp_min(0.)
    nu = cost/(g*v).sum().clamp_min(1.e-30)
    return y-nu*v,cost,nu


def decide(w,p,g,y,nu,a,h,lam,b,alpha,budget):
    """Control the reference error at fixed penalty. Audit the actual rounded step."""
    slack = -(g*y).sum()
    correction = g*((-slack).clamp_min(0.)/g.square().sum().clamp_min(1.e-30))
    v = y-correction
    residual = b*v-p+nu*g
    if a is not None:
        residual = residual + lam*(a@(a.T@v)+(v@h)@h.T)
    norm = p.norm()
    denom = norm.clamp_min(1.e-20)
    station = residual.norm()
    comp = nu*slack.clamp_min(0.)
    rho = correction.norm()+.5*(station+(station.square()+4.*b*comp).sqrt())/b
    radius = (((p*y).sum()+norm*rho).clamp_min(0.)/b).sqrt()
    center = 1.-.5*alpha
    maximum = (budget*norm+(1.-alpha)*radius)/(radius+rho).clamp_min(1.e-30)
    factor = torch.where(norm>0.,maximum.clamp(center,1.),torch.ones_like(norm))
    x = y*factor
    written = (w+x)-w
    rounding = (written-x).norm()
    error = rounding+factor*rho+(factor+alpha-1.).clamp_min(0.)*radius
    middle = (center*rho+.5*alpha*radius)/denom
    uphill = ((g*written).sum().clamp_min(0.)/(denom*g.norm()).clamp_min(1.e-30))
    row = torch.stack([torch.ones_like(norm),factor,(factor<1.-1.e-6).to(w),
                       -(g*y).sum(),-(g*written).sum(),error/denom,
                       (rho+alpha*radius)/denom,middle,rounding/denom,rho/denom,
                       error/denom,uphill])
    return x,row


class IntervalMetric(LocalMetric):
    fields = ("count","factor_sum","shortened","base_work","actual_work","bound_sum",
              "unscaled_sum","center_sum","max_rounding","max_local","max_bound","max_uphill")

    def __init__(self,params,lr=.1,*,budget=.5,**kwargs):
        if not .5<=budget<=1.:
            raise ValueError("require a relative budget between .5 and 1")
        SplitMetric.__init__(self,params,lr,**kwargs)
        for cfg in self.param_groups:
            if not cfg["guard"]:
                raise ValueError("the halfspace must be active")
            cfg.update(budget=budget)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim<2:
            return
        cfg = next(c for c in self.param_groups if any(q is p for q in c["params"]))
        b,alpha = envelope(cfg["penalty"],*s.get("interval",(0.,0.)))
        s.update(lower=b,alpha=alpha,robust=p.new_zeros(len(self.fields)))
        if b!=1.:
            s["coeffs"] = factors(s["left"],s["right"],cfg["penalty"]/b,p)

    def _local(self,w,g,h,radius,s,cfg):
        p = -radius*s["scale"]*soften(h,cfg["iterations"])
        y,cost,nu = candidate(p,g,s["coeffs"],s["lower"])
        a,r = (s["left"].to(w),s["right"].to(w)) if "left" in s else (None,None)
        x,stats = decide(w,p,g,y,nu,a,r,cfg["penalty"],s["lower"],s["alpha"],cfg["budget"])
        s["robust"][:8].add_(stats[:8])
        s["robust"][8:].copy_(torch.maximum(stats[8:],s["robust"][8:]))
        return p,x,cost

    @torch.no_grad()
    def finish_task(self):
        before = []
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s = self.state.get(p,{})
                if p.ndim<2 or "audit" not in s:
                    continue
                new = None
                if "left" in s:
                    d = p.flatten(1)-s["entry"]
                    r = s["contrast"]-(s["balance"]/s["audit"][0])*d
                    new = sketch(d,r,cfg["rank"],None,cfg["split"])[:2]
                before.append((p,s,new))
        result = super().finish_task()
        values = []
        for p,s,new in before:
            minus,plus = s.get("interval",(0.,0.))
            low,high = 0.,0.
            if new is not None:
                for key,recent in zip(("left","right"),new,strict=True):
                    v,w = interval(s[key],recent,self.state[p][key])
                    low += v
                    high += w
            self.state[p]["interval"] = (minus+low,plus+high)
            line = [minus,plus,low,high,s["lower"],s["alpha"],*s["robust"].tolist()]
            if not all(math.isfinite(v) for v in line):
                raise ArithmeticError("nonfinite interval statistics")
            values.append(line)
        result.update(interval=values,interval_fields=["minus","plus","new_minus","new_plus",
                                                       "lower","alpha",*self.fields])
        return result
