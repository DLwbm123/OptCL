"""Use running gradient energy marginals to set a rectangular matrix metric."""
from pathlib import Path
import sys
import math
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_split_v230.optimizer import SplitMetric,soften,descent,unit


def equilibrate(g,h,row,col,cfg):
    energy = g.square()
    value = energy.sum()
    inverse = 1./value.clamp_min(1.e-30)
    a = g.size(0)*energy.sum(1,keepdim=True)*inverse
    b = g.size(1)*energy.sum(0,keepdim=True)*inverse
    decay = cfg["decay"]
    row.lerp_(torch.where(value>0.,a,row),1.-decay)
    col.lerp_(torch.where(value>0.,b,col),1.-decay)
    power = cfg["power"]
    floor = cfg["damping"]
    l = (floor+(1.-floor)*row).pow(-power)
    r = (floor+(1.-floor)*col).pow(-power)
    inner = soften(l*h*r,cfg["iterations"])
    return unit(l*inner*r),l,r


class BalancedMetric(SplitMetric):
    def __init__(self,params,lr=.1,*,decay=.98,damping=.1,power=.25,**kwargs):
        if not (0<=decay<1 and 0<damping<=1 and 0<=power<=.5):
            raise ValueError("invalid marginal settings")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            assert cfg["guard"]
            cfg.update(decay=decay,damping=damping,power=power)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim>=2:
            w = p.flatten(1)
            s.update(row=p.new_ones((w.size(0),1)),col=p.new_ones((1,w.size(1))),margins=p.new_zeros(6))

    def _kernel(self,active):
        for p,cfg in active:
            if p.ndim<2:
                super()._kernel([(p,cfg)])
                continue
            g,w = p.grad.flatten(1),p.flatten(1)
            s = self.state[p]
            beta = cfg["beta"]
            s["m"].lerp_(g,1.-beta)
            h = torch.lerp(g,s["m"],beta)
            radius = math.sqrt(g.numel())*cfg["rms"]*(cfg["lr"]/cfg["base"])
            driver,l,r = equilibrate(g,h,s["row"],s["col"],cfg)
            proposal = -radius*s["scale"]*driver
            step,cost = descent(proposal,g,s["coeffs"])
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
            line = torch.stack([one,one*int("left" in s),proposal.square().sum(),size,
                                (proposal-d).square().sum(),work,(work<0.).to(g),cost,uphill,
                                (cost>0.).to(g),s["scale"],grad,one*radius**2,-(proposal*g).sum()])
            s["audit"].add_(line)
            shares = (s["row"].square().mean(),s["col"].square().mean())
            s["margins"].add_(torch.stack([l.min(),l.max(),r.min(),r.max(),*shares]))
            p.copy_(value.view_as(p))

    @torch.no_grad()
    def finish_task(self):
        audit = []
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s = self.state.get(p,{})
                if "margins" in s:
                    audit.append(s["margins"]/s["audit"][0])
        stats = super().finish_task()
        if audit:
            audit = torch.stack(audit)
            if not torch.isfinite(audit).all():
                raise ArithmeticError("marginal statistics are not finite")
            stats.update(margins=audit.tolist(),
                         margin_columns=["row_min","row_max","col_min","col_max","row_mu2","col_mu2"])
        return stats
