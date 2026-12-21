"""Couple structured and weakly structured proposals through their descent work."""
from pathlib import Path
import sys
import math
from collections import defaultdict
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_pool_v236.optimizer import PooledMetric
from matrix_split_v230.optimizer import soften, descent


def allocate(a,b,ratio,limit):
    optimum = (ratio*b/a.clamp_min(1.e-30)).clamp(1./limit,limit)
    return torch.where(a+b>1.e-25,optimum,1.)


class WorkMetric(PooledMetric):
    """Scale the structural component to a prescribed average descent ratio.

    Either component can vanish without disabling the optimizer. All operation
    groups are local to one device and one parameter group.
    """
    names = ("work_structured","work_free","assigned_structured","gain","lower","upper","residual")

    def __init__(self,params,lr=.1,*,ratio=.25,limit=8.,window=.95,**kwargs):
        if not (ratio>0. and limit>=1. and 0.<=window<1. and all(math.isfinite(x) for x in [ratio,limit,window])):
            raise ValueError("invalid allocation rule")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(ratio=ratio,limit=limit,window=window)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim>=2:
            s["value"] = p.new_zeros(())
            s["budget"] = p.new_zeros(len(self.names),dtype=torch.double)

    def _kernel(self,active):
        groups = defaultdict(list)
        for p,cfg in active:
            groups[(p.device,id(cfg))].append(p)
        by_group = {id(cfg):cfg for _,cfg in active}
        for (_,index),params in groups.items():
            self._group(params,by_group[index])

    def _group(self,params,cfg):
        vectors,queue,past,present = [],[],[],[]
        for p in params:
            s = self.state[p]
            if p.ndim<2:
                vectors.append(p)
                continue
            g = p.grad.flatten(1)
            beta = cfg["beta"]
            s["m"].lerp_(g,1.-beta)
            h = torch.lerp(g,s["m"],beta)
            radius = math.sqrt(g.numel())*cfg["rms"]*(cfg["lr"]/cfg["base"])
            proposal = -radius*s["scale"]*soften(h,cfg["iterations"])
            step,cost = descent(proposal,g,s["coeffs"])
            value = (-(g*step).sum()).clamp_min(0.)
            s["value"].lerp_(value,1.-cfg["window"])
            split = torch.stack((1.-s["scale"],s["scale"]))
            past.append(split*s["value"])
            present.append(split*value)
            queue.append((p,g,proposal,step,cost,radius))

        gain = 1.
        if queue:
            a,b = torch.stack(past).sum(0).unbind()
            u,v = torch.stack(present).sum(0).unbind()
            gain = allocate(a,b,cfg["ratio"],cfg["limit"])
            low,high = (gain<=1./cfg["limit"]).to(a),(gain>=cfg["limit"]).to(a)
            residual = (a*gain-cfg["ratio"]*b).abs()/(a+b).clamp_min(1.e-30)
            self.state[queue[0][0]]["budget"].add_(torch.stack([u,v,u*gain,gain,low,high,residual]).double())

        for p in vectors:
            s = self.state[p]
            f = cfg["vector_factor"] if s.get("previous",False) else 1.
            factor = s["scale"]+(1.-s["scale"])*gain
            p.add_(p.grad*s["scale"]*factor,alpha=-.6823278038280193*cfg["lr"]*f)
            s["audit"][0].add_(1.)
        for p,g,proposal,step,cost,radius in queue:
            s = self.state[p]
            w = p.flatten(1)
            factor = s["scale"]+(1.-s["scale"])*gain
            val = w+factor*step
            d = val-w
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
            p.copy_(val.view_as(p))

    @torch.no_grad()
    def finish_task(self):
        values = [s["budget"].cpu() for s in self.state.values() if "budget" in s]
        stats = super().finish_task()
        if values:
            vals = torch.stack(values).sum(0)
            if not torch.isfinite(vals).all():
                raise ArithmeticError("nonfinite work allocation")
            stats["allocation"] = dict(zip(self.names,vals.tolist(),strict=True))
        return stats
