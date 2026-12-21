"""Learn how much of a protected step's immediate descent survives one more update."""
from pathlib import Path
import math
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_split_v230.optimizer import unit


def fit(a,b,trust):
    """Discounted constrained least squares, with a tie at zero information."""
    c = (trust+1.)*a
    h = trust*a+b
    r = (h/c.clamp_min(1.e-25)).clamp(.25,1.)
    return torch.where(c>1.e-25,r,torch.ones_like(a))


class PredictiveMetric(AdaptiveMetric):
    fit_fields = ("count","available","previous","next","scale","low","high",
                  "original_sq","scaled_sq","max_kkt","max_relative","max_uphill")

    def __init__(self,params,lr=.1,*,discount=.96875,trust=1.,predict=True,**kwargs):
        if not (0.<=discount<1. and 0.<trust<math.inf):
            raise ValueError("bad predictive setting")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(discount=discount,trust=trust,predict=predict)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if s.get("coeffs") is not None:
            s.update(previous_direction=torch.zeros_like(s["entry"]),regression=p.new_zeros(3),
                     certificate=p.new_zeros(len(self.fit_fields)))

    def _local(self,w,g,h,radius,s,cfg):
        p,y,cost = super()._local(w,g,h,radius,s,cfg)
        if "regression" not in s or not cfg["predict"]:
            return p,y,cost
        a,b,j = s["regression"].unbind()
        u = s["previous_direction"]
        ng = unit(g)
        nxt = -(ng*u).sum()
        a.mul_(cfg["discount"]).add_(j.square())
        b.mul_(cfg["discount"]).add_(nxt*j)
        rate = fit(a,b,cfg["trust"])
        step = rate*y
        d = w+step-w
        u.copy_(unit(d))
        score = -(ng*u).sum()
        s["certificate"][:9].add_(torch.stack([
            torch.ones_like(rate),j>0.,j,nxt,rate,rate<=.25,rate>=1.,
            y.square().sum(),step.square().sum()]))
        j.copy_(score.clamp_min(0.))
        derivative = (rate*(1.+cfg["trust"])-cfg["trust"])*a-b
        gap = torch.maximum((rate-.25)*derivative,(rate-1.)*derivative).clamp_min(0.)
        rel = (d-step).norm()/p.norm().clamp_min(1.e-20)
        diag = torch.stack([gap/(a+b.abs()).clamp_min(1.e-20),rel,
                            (ng*d).sum().clamp_min(0.)/p.norm().clamp_min(1.e-20)])
        v = s["certificate"][9:]
        v.copy_(torch.maximum(v,diag))
        return p,step,cost

    @torch.no_grad()
    def finish_task(self):
        stats = []
        for cfg in self.param_groups:
            if cfg["predict"]:
                for p in cfg["params"]:
                    s = self.state[p]
                    if "certificate" in s:
                        stats.append(s["certificate"].tolist())
        info = super().finish_task()
        info.update(predict=stats,predict_fields=list(self.fit_fields))
        return info
