"""Adjust incoming dual curvature using previous reliable displacement mass."""
import math
from pathlib import Path
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_dual_v244.optimizer import DualMetric,LocalMetric,leader,insensitive,descent


def adjusted(a,e,radius,noise,pressure):
    # Fixed-state solution of a strongly convex quadratic over a Frobenius ball.
    r = a.norm().square()/e.clamp_min(1.e-30)
    gain = (1.+pressure/(1.+r)).sqrt()
    z,n,b = leader(a,e,radius,noise/gain)
    return z,n,b,gain


class CompetitionMetric(DualMetric):
    fields = ["exposure","gain","base_norm","new_norm","shift","max_radius","max_uphill"]

    def __init__(self,params,lr=.1,*,coefficient=.5,**kwargs):
        if not math.isfinite(coefficient) or coefficient<0.:
            raise ValueError("invalid pressure")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(coefficient=coefficient)

    def invalidate(self):
        super().invalidate()
        self._history = {}

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if "total" not in s:
            return
        cfg = next(c for c in self.param_groups if any(q is p for q in c["params"]))
        if id(cfg) not in self._history:
            numer,denom = 0.,0.
            for q in cfg["params"]:
                if q.ndim<2:
                    continue
                past = self.state[q]
                v = cfg["prior"]*float(past["score"])
                weight = v/(1.+v)
                numer += weight*past.get("cumulative",0.)
                denom += weight
            self._history[id(cfg)] = numer/denom if denom else 0.
        s["exposure"] = self._history[id(cfg)]
        s["response"] = p.new_zeros(6)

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
        rate = min(1.,cfg["tracking"]*cfg["lr"]/cfg["base"])
        update = torch.lerp(y,rate*(z-w),gate)
        actual,dual = descent(update,g,None)
        s["dual"].add_(torch.stack([gate,(n>=b).to(g),(dual>0.).to(g),
                                    (actual-y).square().sum(),-(actual*g).sum()]))
        vals = s["response"]
        vals[:4].add_(torch.stack([gain,orig.norm(),z.norm(),(z-orig).norm()]))
        up = (g*actual).sum().clamp_min(0.)/(g.norm()*actual.norm()).clamp_min(1.e-30)
        vals[4:].copy_(torch.maximum(vals[4:],torch.stack([z.norm()/limit,up])))
        return proposal,actual,cost

    @torch.no_grad()
    def finish_task(self):
        active,signals = [],[]
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s = self.state[p]
                if p.ndim>=2 and "audit" in s:
                    active.append((p,s.get("cumulative",0.)))
                if "response" in s:
                    signals.append([s["exposure"],*s["response"].tolist()])
        info = super().finish_task()
        masses = []
        for (p,old),line in zip(active,info["prior_stats"],strict=True):
            inc = .5*(line[4]+line[5])
            if not 0.<=inc<=1.00001:
                raise ArithmeticError("invalid history mass")
            self.state[p]["cumulative"] = old+inc
            masses.append([old,inc,old+inc])
        info.update(masses=masses,response=signals,fields=list(self.fields))
        return info
