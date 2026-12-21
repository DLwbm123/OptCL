"""Choose an unprotected direction of the same local length as the proposed step."""
import math
from pathlib import Path
import sys

import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_split_v230.optimizer import SplitMetric,descent,soften


def length_matched(p,g,context):
    target,cost = descent(p,g,context)
    free,_ = descent(p,g,None)
    speed = torch.linalg.vector_norm(free)
    goal = torch.linalg.vector_norm(target)
    ratio = goal/speed.clamp_min(1.e-30)
    return free*ratio,target,cost,ratio


class Control(SplitMetric):
    def __init__(self,params,lr=.1,*,length_only=False,**kw):
        super().__init__(params,lr,**kw)
        for cfg in self.param_groups:
            assert cfg["guard"]
            cfg.update(length_only=length_only)

    @torch.no_grad()
    def _prepare(self,p):
        super()._prepare(p)
        s = self.state[p]
        if p.ndim>=2 and "match" not in s:
            s["match"] = p.new_zeros(6,dtype=torch.float64)

    def _kernel(self,active):
        for p,cfg in active:
            s = self.state[p]
            if not cfg["length_only"] or p.ndim<2 or s["coeffs"] is None:
                super()._kernel([(p,cfg)])
                continue
            g,w = p.grad.flatten(1),p.flatten(1)
            beta = cfg["beta"]
            s["m"].lerp_(g,1.-beta)
            h = torch.lerp(g,s["m"],beta)
            radius = math.sqrt(g.numel())*cfg["rms"]*(cfg["lr"]/cfg["base"])
            proposal = -radius*s["scale"]*soften(h,cfg["iterations"])
            step,target,cost,ratio = length_matched(proposal,g,s["coeffs"])
            value = w+step
            d = value-w
            work = -(d*g).sum()
            size = d.square().sum()
            grad = g.square().sum()
            uphill = (-work).clamp_min(0.)/(size*grad).sqrt().clamp_min(1.e-30)
            count = s["audit"][0]
            sign = 1.-2.*torch.floor(count/cfg["span"]).remainder(2.)
            s["contrast"].add_(d*sign)
            s["balance"].add_(sign)
            one = torch.ones_like(work)
            line = torch.stack([one,one,proposal.square().sum(),size,
                                (proposal-d).square().sum(),work,(work<0.).to(g),cost,uphill,
                                (cost>0.).to(g),s["scale"],grad,one*radius**2,-(proposal*g).sum()])
            s["audit"].add_(line)
            norm = torch.linalg.vector_norm(proposal).clamp_min(1.e-20)
            gap = (torch.linalg.vector_norm(d)-torch.linalg.vector_norm(target)).abs()/norm
            values = torch.stack((one,gap,-(g*target).sum(),(d-target).square().sum()))
            s["match"][:4].add_(values.double())
            s["match"][4:].copy_(torch.maximum(s["match"][4:],torch.stack((gap,ratio)).double()))
            p.copy_(value.view_as(p))

    @torch.no_grad()
    def finish_task(self):
        rows = [s["match"] for s in self.state.values() if "match" in s]
        stats = super().finish_task()
        if rows:
            z = torch.stack(rows)
            if not torch.isfinite(z).all():
                raise ArithmeticError("nonfinite matching diagnostic")
            n,error,other_work,change = z[:,:4].sum(0).tolist()
            peak,gain = z[:,4:].amax(0).tolist()
            stats["length"] = dict(matched=int(n),mean_error=error/max(1.,n),peak_error=peak,
                                   peak_gain=gain,protected_work=other_work,change_sq=change)
        return stats
