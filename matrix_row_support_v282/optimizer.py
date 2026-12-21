"""Recover the cumulative-gradient support of a centered row-bounded leader."""
from pathlib import Path
import sys
import math
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_row_dual_v276.optimizer import (
    RowDual,LocalMetric,insensitive,leader,adjusted,descent,constrained,
)


def matched(z,mu,iterations,tolerance,cap,allowed):
    x,d = constrained(z,mu,iterations,tolerance)
    ref = z.double()
    y = x.double()
    r = ref.norm().clamp_min(1.e-24)
    s = (y*ref).sum()/r.square()
    ceiling = (cap/r).clamp_min(1.)
    def amount(a):
        return torch.minimum(a.clamp_min(1.e-24).reciprocal().clamp_min(1.),ceiling)
    e = d[6].double()+2.*torch.finfo(z.dtype).eps
    q = amount(s)
    diff = torch.maximum(amount(s-e)-q,q-amount(s+e))
    before = q*y
    cand = before.to(z)
    err = q*e+diff+(cand.double()-before).norm()/r
    use = d[1].bool() & (s>e) & (err<=allowed) & torch.isfinite(cand).all()
    out = torch.where(use,cand,z)
    raw = out.double()
    ratio = raw.norm()/r
    support = (raw*ref).sum()/r.square()
    hit = s*ceiling<1.
    local = raw.norm(dim=1).max()*math.sqrt(z.size(0))/r
    rec = torch.stack([d[0],use,hit & use,torch.where(use,s,1.),support,ratio,
                       torch.where(use,q,1.),torch.where(use,err,0.),
                       torch.where(use,(support-(s*ceiling).clamp_max(1.)).abs(),0.),
                       torch.where(use,(local-q).clamp_min(0.),0.),
                       torch.where(use,raw.mean(0).norm()*math.sqrt(z.size(0))/r,0.),
                       (raw.norm()/cap-1.).clamp_min(0.)])
    return out,rec.to(z)


class MatchedRow(RowDual):
    row_fields = ("count","accepted","limited","before","after","length","gain",
                  "peak_bound","peak_linear","peak_violation","peak_common","peak_excess")

    def __init__(self,params,lr=.1,*,match_tolerance=.01,**kwargs):
        if not 0.<match_tolerance<1.:
            raise ValueError("invalid error bound")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(match_tolerance=match_tolerance)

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
        z,record = matched(z,cfg["curvature"],cfg["iterations_row"],cfg["row_tolerance"],
                           limit,cfg["match_tolerance"])
        info = s["row"]
        info[:7].add_(record[:7])
        info[7:].copy_(torch.maximum(info[7:],record[7:]))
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
