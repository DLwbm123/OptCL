"""Keep first-order work and size while controlling centered Gram concentration."""
from pathlib import Path
import sys
import math
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric


def inner(x,y):
    return (x*y).sum()


def unit(x):
    return x/x.norm().clamp_min(1.e-25)


def gradient(w):
    z = unit(w-w.mean(0,keepdim=True))
    t = z@(z.T@z) if z.size(0)>z.size(1) else (z@z.T)@z
    score = inner(z,t)
    return score,t-score*z


def turn(g,d,h,angle):
    """Closest step in the trust cap with the smallest positive linearized violation."""
    n,u = unit(g),unit(h)
    base = inner(d,n)*n
    x = d-base
    x = x-inner(x,n)*n
    radius = x.norm()
    e = unit(x)
    normal = u-inner(u,n)*n
    a = inner(normal,e)
    v = normal-a*e
    v = v-inner(v,n)*n
    v = v-inner(v,e)*e
    b = v.norm()
    scale = (a.square()+b.square()).sqrt()
    offset = inner(base,u)
    phi = torch.atan2(b,a)
    target = (-offset/(radius*scale).clamp_min(1.e-30)).clamp(-1.,1.).acos()
    theta = (target-phi).clamp(0.,angle)
    valid = (radius>1.e-5*d.norm()) & (b>1.e-5) & (h.norm()>1.e-12)
    active = valid & (inner(d,u)>0.) & (theta>0.)
    cand = base+radius*(theta.cos()*e-theta.sin()*unit(v))
    out = torch.where(active,cand,d)
    return out,valid,active,theta


class ContrastMetric(AdaptiveMetric):
    gram_fields = ("steps","valid","active","saturated","angle","before","after",
                   "gain","peak_length","peak_work","peak_increase","peak_uphill")

    def __init__(self,params,lr=.1,*,turn_degrees=30.,**kwargs):
        if not 0.<=turn_degrees<=90.:
            raise ValueError("invalid cone")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(turn_degrees=turn_degrees)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim<2 or p.size(0)<3 or p.numel()//p.size(0)<2:
            return
        cfg = next(c for c in self.param_groups if any(q is p for q in c["params"]))
        if cfg["turn_degrees"] and "previous" not in s and float(s["scale"])>.5:
            s["measure"] = p.new_zeros(2)
        if cfg["turn_degrees"] and s.get("symmetric",False):
            s["record"] = p.new_zeros(len(self.gram_fields))

    def _local(self,w,g,h,radius,s,cfg):
        proposal,d,cost = super()._local(w,g,h,radius,s,cfg)
        if "measure" in s:
            s["measure"].add_(torch.stack([g.sum(0).square().sum(),g.square().sum()]))
        if "record" not in s:
            return proposal,d,cost
        score,v = gradient(w)
        limit = math.radians(cfg["turn_degrees"])
        out,valid,active,theta = turn(g,d,v,limit)
        y = w+out
        written = y-w
        r = s["record"]
        denom = proposal.norm().clamp_min(1.e-25)
        n,a = unit(g),unit(v)
        start = inner(a,d)/denom
        end = inner(a,written)/denom
        r[:8].add_(torch.stack([torch.ones_like(score),valid,active,
                                active & (theta>=limit-1.e-6),active*theta,
                                start.clamp_min(0.),end.clamp_min(0.),start-end]))
        peaks = torch.stack([(written.norm()-d.norm()).abs()/denom,
                             inner(n,written-d).abs()/denom,(end-start).clamp_min(0.),
                             inner(n,written).clamp_min(0.)/denom])
        r[8:].copy_(torch.maximum(r[8:],peaks))
        return proposal,out,cost

    @torch.no_grad()
    def finish_task(self):
        keep,observed,records = [],[],[]
        idx = -1
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s = self.state.get(p,{})
                if "audit" not in s or p.ndim<2:
                    continue
                idx += 1
                if "measure" in s:
                    a,b = s["measure"].tolist()
                    eligible = b>0. and a<=cfg["threshold"]*b
                    observed.append([idx,a,b,float(eligible)])
                    if eligible:
                        keep.append(p)
                if "record" in s:
                    a,_ = gradient(s["entry"])
                    b,_ = gradient(p.flatten(1))
                    records.append([idx,float(a),float(b),*s["record"].tolist()])
                    keep.append(p)
        info = super().finish_task()
        for p in keep:
            self.state[p]["symmetric"] = True
        info.update(observed=observed,gram=records,
                    gram_fields=["index","initial","final",*self.gram_fields])
        return info
