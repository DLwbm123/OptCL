"""Control the norm and temporal weights independently on the same state."""
from pathlib import Path
import sys
import math
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_dual_v244.optimizer import DualMetric,LocalMetric,leader,insensitive,descent


def choose(z,u,fixed,uniform):
    s = z.norm()
    q = z if not uniform else -u
    n = q.norm()
    scale = fixed*math.sqrt(z.size(0)) if fixed else s
    proposal = q*(scale/n.clamp_min(1.e-20))
    use = (n>1.e-20)&(s>1.e-20)
    return torch.where(use,proposal,z),use


class LeaderMetric(DualMetric):
    fields = ["before","after","direction_shift","change","nonzero","peak_norm_gap",
              "peak_angle_gap","peak_uphill"]

    def __init__(self,params,lr=.1,*,fixed=0.,uniform=False,**kwargs):
        if not (math.isfinite(fixed) and fixed>=0.) or (fixed and uniform):
            raise ValueError("change at most one variable")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(fixed=fixed,uniform=uniform)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if "total" in s:
            s.update(observed=p.new_zeros(8))
            if any(c["uniform"] and any(p is q for q in c["params"]) for c in self.param_groups):
                s["sum_unit"] = torch.zeros_like(s["total"])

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
        z,n,b = leader(s["total"],s["energy"],cfg["size"]*math.sqrt(g.size(0)),cfg["noise"])
        if cfg["uniform"]:
            s["sum_unit"].add_(d/d.norm().clamp_min(1.e-20))
        target,use = choose(z,s.get("sum_unit"),cfg["fixed"],cfg["uniform"])
        if not cfg["fixed"] and not cfg["uniform"]:
            target = z
        rate = min(1.,cfg["tracking"]*cfg["lr"]/cfg["base"])
        update = torch.lerp(y,rate*(target-w),gate)
        actual,dual = descent(update,g,None)
        s["dual"].add_(torch.stack([gate,(n>=b).to(g),(dual>0.).to(g),
                                    (actual-y).square().sum(),-(actual*g).sum()]))
        a,c = z.norm(),target.norm()
        dif = (z/a.clamp_min(1.e-20)-target/c.clamp_min(1.e-20)).norm()
        rec = s["observed"]
        rec[:5].add_(torch.stack([a,c,dif,(z-target).norm(),use.to(g)]))
        ref = cfg["fixed"]*math.sqrt(g.size(0)) if cfg["fixed"] else a
        up = (g*actual).sum().clamp_min(0.)/(g.norm()*actual.norm()).clamp_min(1.e-30)
        rec[5:].copy_(torch.maximum(rec[5:],torch.stack([(c-ref).abs()*use,dif,up])))
        return proposal,actual,cost

    @torch.no_grad()
    def finish_task(self):
        rows = [s["observed"] for s in self.state.values() if "observed" in s]
        data = super().finish_task()
        if rows:
            vals = torch.stack(rows)
            if not torch.isfinite(vals).all():
                raise ArithmeticError("invalid work")
            data.update(leader=vals.tolist(),leader_fields=list(self.fields))
        return data
