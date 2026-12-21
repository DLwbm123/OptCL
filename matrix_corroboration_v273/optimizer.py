"""Dampen covariance rotation unless the gradient sum has cross-time support."""
import math
from pathlib import Path
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_competition_v257.optimizer import LocalMetric,insensitive,leader,adjusted,descent
from matrix_dual_geometry_v260.optimizer import response


def support(a,e):
    h = a.square().sum()
    return ((h-e)/h.clamp_min(1.e-25)).clamp(0.,1.)


def combine(z,rotated,weight,valid):
    """Same-radius least-squares consensus with an explicit degeneracy test."""
    x = z.double()
    y = rotated.double()
    length = x.norm()
    frac = weight.double()
    average = torch.lerp(x,y,frac)
    den = average.norm()
    candidate = (average*(length/den.clamp_min(1.e-30))).to(z)
    safe = valid.bool() & (length>1.e-25) & (den>=.70*length) & torch.isfinite(candidate).all()
    out = torch.where(safe & (frac>0.),candidate,z)
    div = length.clamp_min(1.e-25)
    gap = (out.norm().double()-length).abs()/div
    miss = (den*length-(average*out.double()).sum()).abs()/div.square()
    move = (out.double()-x).norm()/div
    return out,torch.stack([safe,move,gap,torch.where(safe,miss,0.)]).to(z)


class Corroborated(AdaptiveMetric):
    extra_names = ("active","accepted","support","zero","raw_turn","turn","peak_gap",
                   "peak_defect","peak_error","peak_objective","peak_uphill")

    def __init__(self,params,lr=.1,*,features=8,trial=50419,ridge=.001,pressure=16.,
                 accuracy=.001,rounds=21,**kwargs):
        if not (isinstance(features,int) and features>0 and isinstance(trial,int)
                and isinstance(rounds,int) and 0<=rounds<=24 and 0.<accuracy<1.
                and 0.<ridge<math.inf and 0.<=pressure<math.inf):
            raise ValueError("invalid covariance options")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(features=features,trial=trial,ridge=ridge,pressure=pressure,
                       accuracy=accuracy,rounds=rounds)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if "total" not in s:
            return
        cfg = next(c for c in self.param_groups if any(q is p for q in c["params"]))
        if not cfg["pressure"]:
            return
        m,n = s["entry"].shape
        k = min(cfg["features"],n)
        gen = torch.Generator(device=p.device).manual_seed(cfg["trial"]+m*1031+n)
        omega = torch.randn(n,k,device=p.device,dtype=p.dtype,generator=gen)/math.sqrt(k)
        s.update(omega=omega,observed=torch.zeros_like(omega),
                 eye=torch.eye(k,device=p.device,dtype=p.dtype),certificate=p.new_zeros(len(self.extra_names)))

    def _local(self,w,g,h,radius,s,cfg):
        proposal,y,cost = LocalMetric._local(self,w,g,h,radius,s,cfg)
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
        limit = cfg["size"]*math.sqrt(g.size(0))
        orig,n,b = leader(s["total"],s["energy"],limit,cfg["noise"])
        z,gain = orig,n.new_ones(())
        pressure = cfg["coefficient"]*s["exposure"]
        if pressure>0.:
            z,n,b,gain = adjusted(s["total"],s["energy"],limit,cfg["noise"],pressure)
        if "omega" in s:
            s["observed"].add_(d.T@(d@s["omega"]))
            x = s["observed"]/s["energy"].clamp_min(1.e-25)
            alt,t = response(z,s["omega"],x,s["eye"],cfg["pressure"],
                             cfg["ridge"],cfg["rounds"],.35*cfg["accuracy"])
            weight = support(s["total"],s["energy"])
            z,f = combine(z,alt,weight,t[1])
            cert = s["certificate"]
            cert[:6].add_(torch.stack([t[0],f[0],weight,(weight==0.).to(g),t[2],f[1]]))
            err = torch.where(f[0].bool(),(2./.70)*weight*t[4],0.)
            cert[6:10].copy_(torch.maximum(cert[6:10],torch.stack([f[2],t[5],err,f[3]])))
        rate = min(1.,cfg["tracking"]*cfg["lr"]/cfg["base"])
        update = torch.lerp(y,rate*(z-w),gate)
        actual,dual = descent(update,g,None)
        s["dual"].add_(torch.stack([gate,(n>=b).to(g),(dual>0.).to(g),
                                    (actual-y).square().sum(),-(actual*g).sum()]))
        vals = s["response"]
        vals[:4].add_(torch.stack([gain,orig.norm(),z.norm(),(z-orig).norm()]))
        up = (g*actual).sum().clamp_min(0.)/(g.norm()*actual.norm()).clamp_min(1.e-30)
        vals[4:].copy_(torch.maximum(vals[4:],torch.stack([z.norm()/limit,up])))
        if "omega" in s:
            cert[10].copy_(torch.maximum(cert[10],up))
        return proposal,actual,cost

    @torch.no_grad()
    def finish_task(self):
        cert = [s["certificate"] for s in self.state.values() if "certificate" in s]
        info = super().finish_task()
        if cert:
            values = torch.stack(cert)
            if not torch.isfinite(values).all():
                raise ArithmeticError("invalid aggregation statistics")
            info.update(blend=values.tolist(),blend_fields=list(self.extra_names))
        return info
