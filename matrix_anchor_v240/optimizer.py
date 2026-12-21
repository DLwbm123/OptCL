"""Suppress the initial direction only when two independent tests allow motion."""
from pathlib import Path
import sys
import math
import torch

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_pool_v236.optimizer import PooledMetric
from matrix_split_v230.optimizer import soften, descent, unit
from matrix_symmetry_v235.optimizer import insensitive


def basis(w):
    shifted = w-w[:1]
    return unit(shifted-shifted.mean(dim=0,keepdim=True))


def projection(y,u):
    return y.mean(dim=0,keepdim=True)+u*(u*y).sum()


def prox(w,y,g,u,strength):
    """Squared projected-parameter penalty, with a gradient halfspace."""
    a = strength/(1.+strength)
    free = y-a*projection(w+y,u)
    normal = g-a*projection(g,u)
    dual = (free*g).sum().clamp_min(0.)/(normal*g).sum().clamp_min(1.e-30)
    return free-dual*normal,dual


class LocalMetric(PooledMetric):
    """Keep the v230 writeback and accounting common across local variants."""

    def _local(self,w,g,h,radius,s,cfg):
        proposal = -radius*s["scale"]*soften(h,cfg["iterations"])
        step,cost = descent(proposal,g,s["coeffs"])
        return proposal,step,cost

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
            proposal,step,cost = self._local(w,g,h,radius,s,cfg)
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
            p.copy_(value.view_as(p))


class AnchorMetric(LocalMetric):
    """Control initialization noise in weakly structured, row-balanced updates."""
    names = ["index","confidence","strength","changed_sq","corrections","init","norm",
             "projected","common","entry_direction"]

    def __init__(self,params,lr=.1,*,pull=4.,window=.95,threshold=.002,**kwargs):
        if not (0<=window<1. and threshold>0 and pull>=0 and
                all(math.isfinite(x) for x in (pull,window,threshold))):
            raise ValueError("invalid initialization penalty")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            if not cfg["guard"]:
                raise ValueError("descent constraint required")
            cfg.update(pull=pull,window=window,threshold=threshold)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim>=2 and p.size(0)>1 and float(s["scale"])>.5:
            s.update(axis=basis(s["entry"]),combined=p.new_zeros(()),
                     energy=p.new_zeros(()),anchor=p.new_zeros(4))

    def _local(self,w,g,h,radius,s,cfg):
        proposal,y,cost = super()._local(w,g,h,radius,s,cfg)
        if "axis" not in s:
            return proposal,y,cost
        gamma = 1.-cfg["window"]
        s["combined"].lerp_(g.sum(0).square().sum(),gamma)
        s["energy"].lerp_(g.square().sum(),gamma)
        q = insensitive(s["combined"],s["energy"],cfg["threshold"])
        gate = q*(2.*s["scale"]-1.).square()
        strength = cfg["pull"]*gate*torch.linalg.vector_norm(y)/math.sqrt(w.size(0))
        step,dual = prox(w,y,g,s["axis"],strength)
        s["anchor"].add_(torch.stack([q,strength,(step-y).square().sum(),(dual>0.).to(g)]))
        return proposal,step,cost

    @torch.no_grad()
    def finish_task(self):
        records = []
        index = -1
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s = self.state.get(p,{})
                if p.ndim<2 or "audit" not in s:
                    continue
                index += 1
                if "axis" not in s:
                    continue
                w = p.flatten(1)
                norm = torch.linalg.vector_norm
                records.append(torch.stack([p.new_tensor(float(index)),*s["anchor"].unbind(),
                                            norm(s["entry"]),norm(w),norm(projection(w,s["axis"])),
                                            norm(w.mean(0))*math.sqrt(w.size(0)),(s["axis"]*w).sum()]))
        stats = super().finish_task()
        if records:
            records = torch.stack(records)
            if not torch.isfinite(records).all():
                raise ArithmeticError("nonfinite projection metrics")
            stats.update(anchor=records.tolist(),anchor_columns=list(self.names))
        return stats
