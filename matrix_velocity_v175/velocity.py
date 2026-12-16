"""Controlled time averaging and magnitude of the same native spectral step."""
from collections import defaultdict
from pathlib import Path
import math
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"matrix_channels_v172"))
from geometry import Metric,cubic,inner
from update import flat,batch


def size(groups):
    return torch.cat([inner(w,w).sqrt().flatten() for w in (batch(ps) for ps in groups)])


class Velocity:
    @torch.no_grad()
    def __init__(self,model,stage,book,rule,plan):
        self.rule=rule
        assert rule in ("rms","inertia","both")
        self.model=model
        self.plan=plan
        self.beta=plan["beta"]
        self.rate=plan["rate"]
        self.calls=0
        self.graph=None
        groups=defaultdict(list)
        self.vectors=[]
        for p in model.parameters():
            if p.ndim==1:
                self.vectors.append(p)
            else:
                groups[tuple(flat(p).shape)].append(p)
        self.groups=list(groups.values())
        assert sum(map(len,self.groups))==22
        x=self.groups[0][0]
        self.metric=Metric(x.device,x.dtype)
        self.vector_rate=-self.rate*cubic(x.new_ones(()))*(.25 if stage else 1.)
        self.acc=[] if rule=="rms" else [torch.zeros_like(batch(ps)) for ps in self.groups]
        self.mass=x.new_zeros(())
        self.total=x.new_zeros(7,dtype=torch.float64)
        self.peak=self.total.clone()
        self.early=self.total.clone()
        self.entry=size(self.groups)
        assert book is None if not stage else torch.equal(book,self.entry)

    def zero_grad(self):
        self.model.zero_grad(set_to_none=False)

    def kernel(self):
        if self.acc:
            self.mass.mul_(self.beta).add_(1-self.beta)
        values=[]
        for i,ps in enumerate(self.groups):
            w=batch(ps)
            g=batch(ps,True)
            if self.acc:
                v=self.acc[i]
                v.mul_(self.beta).add_(g,alpha=1-self.beta)
                h=v/self.mass
            else:
                h=g
            d=-self.rate*(self.metric(h)@h)
            if self.rule!="inertia":
                factor=self.rate/self.plan["rate"]*self.plan["target"]*math.sqrt(d.size(-2)*d.size(-1))
                d=d*(factor/inner(d,d).sqrt().clamp_min(1e-20))
            y=w+d
            dx=y-w
            for p,t in zip(ps,y.unbind(0),strict=True):
                flat(p).copy_(t)
            values.append(torch.cat((inner(dx,dx),inner(g,g),inner(h,h),-inner(dx,g),
                                     -inner(dx,h),inner(g,h)),dim=-1).reshape(-1,6))
        for p in self.vectors:
            p.add_(p.grad*self.vector_rate)
        d,g,h,a,b,c=torch.cat(values).double().sum(0).unbind()
        cos=lambda x,y,z:x/(y*z).clamp_min(1e-48).sqrt()
        phase=torch.stack([d.sqrt(),cos(a,d,g),cos(b,d,h),cos(c,g,h),(a<0).double(),a,b])
        self.total.add_(phase)
        self.peak.copy_(torch.maximum(self.peak,phase))

    @torch.no_grad()
    def step(self,rate):
        if self.rate!=rate:
            self.graph=None
            self.vector_rate.mul_(rate/self.rate)
            self.rate=rate
        if self.calls<5:
            self.kernel()
        else:
            if self.graph is None:
                self.addresses=[p.grad.data_ptr() for p in self.model.parameters()]
                self.graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.kernel()
            else:
                assert self.addresses==[p.grad.data_ptr() for p in self.model.parameters()]
            self.graph.replay()
        self.calls+=1
        if self.calls==32:
            self.early.copy_(self.total/32)

    @torch.no_grad()
    def finish(self):
        self.graph=None
        assert self.calls==1420
        end=size(self.groups)
        keys=("norm","gradient_cos","driver_cos","alignment","uphill","gradient_work","driver_work")
        def read(row):
            result=dict(zip(keys,row.tolist(),strict=True))
            assert all(math.isfinite(q) for q in result.values())
            return result
        data=dict(steps=self.calls,stored=22,momentum_bytes=sum(x.numel()*x.element_size() for x in self.acc),
                  early=read(self.early),mean=read(self.total/self.calls),peak=read(self.peak),
                  parameter_norm_ratio=float(end.norm()/self.entry.norm()))
        assert data["mean"]["driver_work"]>0 and data["peak"]["driver_cos"]<=1.00001
        return end,data
