"""Continue a centered dual reference from the actual parameter and one scalar."""
from pathlib import Path
import sys
import math
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_competition_v257.optimizer import adjusted,insensitive,descent


def carry(a,e,entry,prior,radius,noise):
    """Solve the centered quadratic including inherited curvature and the ball."""
    center = entry-entry.mean(0,keepdim=True)
    force = prior*center-a
    rate = (prior*prior+(noise/radius)**2*e).sqrt()
    cap = force.norm()/radius
    scale = torch.maximum(rate,cap)
    z = force/scale.clamp_min(1.e-25)
    return z,force,rate,scale


class CarryMetric(AdaptiveMetric):
    fields_anchor = ("steps","gate","distance","work","boundary","max_radius",
                     "max_station","max_complement","max_uphill","max_common")

    def __init__(self,params,lr=.1,*,carry=True,**kwargs):
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(carry=bool(carry))

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        cfg = next(c for c in self.param_groups if any(q is p for q in c["params"]))
        if "curvature" in s and cfg["carry"] and cfg["weight"]:
            s.update(force_sum=torch.zeros_like(s["entry"]),sum_sq=p.new_zeros(()),
                     sum_rows=p.new_zeros(()),sum_all=p.new_zeros(()),
                     anchor=p.new_zeros(len(self.fields_anchor)),final_rate=p.new_zeros(()))

    def _local(self,w,g,h,radius,s,cfg):
        proposal,base,cost = super()._local(w,g,h,radius,s,cfg)
        if "force_sum" not in s:
            return proposal,base,cost
        gamma = 1.-cfg["window"]
        s["sum_rows"].lerp_(g.sum(0).square().sum(),gamma)
        s["sum_all"].lerp_(g.square().sum(),gamma)
        q = insensitive(s["sum_rows"],s["sum_all"],cfg["threshold"])
        gate = cfg["weight"]*q*(2.*s["scale"]-1.).clamp_min(0.).square()
        d = g-g.mean(0,keepdim=True)
        s["force_sum"].add_(d)
        s["sum_sq"].add_(d.square().sum())
        limit = cfg["size"]*math.sqrt(g.size(0))
        z,f,rate,scale = carry(s["force_sum"],s["sum_sq"],s["entry"],
                               s["curvature"],limit,cfg["noise"])
        s["final_rate"].copy_(scale)
        rho = min(1.,cfg["tracking"]*cfg["lr"]/cfg["base"])
        p = torch.lerp(proposal,rho*(z-w),gate)
        dx,dual = descent(p,g,s["coeffs"])
        written = (w+dx)-w
        work = -(g*written).sum()
        rec = s["anchor"]
        rec[:5].add_(torch.stack([torch.ones_like(q),gate,(dx-base).norm(),work,(scale>rate).to(w)]))
        force = f.norm().clamp_min(1.e-20)
        station = (z*scale-f).norm()/force
        comp = (scale-rate)*(z.norm()-limit).abs()/force
        up = (-work).clamp_min(0.)/(g.norm()*p.norm()).clamp_min(1.e-20)
        common = z.mean(0).norm()*math.sqrt(g.size(0))/limit
        peaks = torch.stack([z.norm()/limit,station,comp,up,common])
        rec[5:].copy_(torch.maximum(rec[5:],peaks))
        return proposal,dx,dual

    @torch.no_grad()
    def finish_task(self):
        pending,records = [],[]
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s = self.state.get(p,{})
                if not cfg["carry"] or "audit" not in s:
                    continue
                if "total" in s:
                    limit = cfg["size"]*math.sqrt(p.size(0))
                    pressure = cfg["coefficient"]*s["exposure"]
                    _,n,b,_ = adjusted(s["total"],s["energy"],limit,cfg["noise"],pressure)
                    rate = float(torch.maximum(n,b))/limit
                    weight = float(s["dual"][0]/s["audit"][0])
                elif "anchor" in s:
                    rate = float(s["final_rate"])
                    weight = float(s["anchor"][1]/s["audit"][0])
                    records.append([s["curvature"],rate,*s["anchor"].tolist()])
                else:
                    continue
                if not math.isfinite(rate) or not math.isfinite(weight):
                    raise ArithmeticError("nonfinite curvature")
                if weight>=.5 and rate>0.:
                    pending.append((p,rate))
        info = super().finish_task()
        for p,k in pending:
            self.state[p]["curvature"] = k
        info.update(curvature=[k for p,k in pending],anchors=records,
                    anchor_fields=["entry","exit",*self.fields_anchor])
        return info
