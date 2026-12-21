"""Sketch the right gradient covariance, with a checked small inverse per step."""
import math
from pathlib import Path
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_dual_v244.optimizer import DualMetric,LocalMetric,leader,insensitive,descent


def response(z,omega,y,eye,pressure,ridge,rounds,accuracy):
    """Rotate a reference, keeping its length. Repair an inaccurate solve by abstaining."""
    a = z.double()
    omega,y,eye = omega.double(),y.double(),eye.double()
    core = omega.T@y
    core = .5*(core+core.T)+ridge*eye
    m = core+pressure*(y.T@y)
    u = eye/m.norm().clamp_min(1.e-30)
    for _ in range(rounds):
        u = u@(2.*eye-m@u)
    defect = (eye-m@u).norm()
    right = a@y
    root = right@u
    raw = a-pressure*root@y.T
    residual = (right-root@m).norm()
    length,scale = a.norm(),raw.norm()
    err = pressure*residual*y.norm()*u.norm()/(1.-defect).clamp_min(1.e-20)
    bound = 2.*err/scale.clamp_min(1.e-30)
    candidate = (raw*(length/scale.clamp_min(1.e-30))).to(z)
    safe = (defect<.5)&(bound<=accuracy)&(scale>1.e-25)&torch.isfinite(candidate).all()
    active = length>1.e-25
    out = torch.where(safe,candidate,z)
    valid = active&safe
    rel = (out-z).norm()/length.clamp_min(1.e-20)
    gap = (out.norm()-length).abs()/length.clamp_min(1.e-20)
    return out,torch.stack([active,valid,rel,gap,torch.where(valid,bound,0.),
                            torch.where(valid,defect,0.)]).to(z)


class GeometryMetric(DualMetric):
    columns_extra = ["active","accepted","turn","peak_gap","peak_bound","peak_defect","peak_uphill"]

    def __init__(self,params,lr=.1,*,features=8,trial=50419,ridge=.001,pressure=16.,
                 accuracy=.001,rounds=17,**kwargs):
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
                 eye=torch.eye(k,device=p.device,dtype=torch.double),certificate=p.new_zeros(7))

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
        if "omega" in s:
            s["observed"].add_(d.T@(d@s["omega"]))
            x = s["observed"]/s["energy"].clamp_min(1.e-25)
            z,observed = response(z,s["omega"],x,s["eye"],cfg["pressure"],
                                  cfg["ridge"],cfg["rounds"],cfg["accuracy"])
        rate = min(1.,cfg["tracking"]*cfg["lr"]/cfg["base"])
        update = torch.lerp(y,rate*(z-w),gate)
        actual,dual = descent(update,g,None)
        s["dual"].add_(torch.stack([gate,(n>=b).to(g),(dual>0.).to(g),
                                    (actual-y).square().sum(),-(actual*g).sum()]))
        if "omega" in s:
            record = s["certificate"]
            record[:3].add_(observed[:3])
            record[3:6].copy_(torch.maximum(record[3:6],observed[3:]))
            up = (actual*g).sum().clamp_min(0.)/(actual.norm()*g.norm()).clamp_min(1.e-20)
            record[-1].copy_(torch.maximum(record[-1],up))
        return proposal,actual,cost

    @torch.no_grad()
    def finish_task(self):
        summary = [s["certificate"] for s in self.state.values() if "certificate" in s]
        data = super().finish_task()
        if summary:
            values = torch.stack(summary)
            if not torch.isfinite(values).all():
                raise ArithmeticError("nonfinite rotation diagnostic")
            data.update(rotation=values.tolist(),rotation_fields=list(self.columns_extra))
        return data
