"""Per-matrix mean input statistics and a constrained quartic step."""
from collections import defaultdict
import math
from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"matrix_channels_v172"))
from geometry import Metric,cubic,inner,tr


def input_sum(module,x):
    if isinstance(module,nn.Linear):
        a=x.reshape(-1,x.shape[-1])
        return a.sum(0),a.size(0)
    assert isinstance(module,nn.Conv2d) and module.groups==1 and module.padding_mode=="zeros"
    # Mean over patch locations for each image, then sum over the batch.
    a=F.unfold(x.sum(0,keepdim=True),module.kernel_size,module.dilation,module.padding,module.stride)
    return a.mean(-1)[0],x.shape[0]


def weights(params,gradient=False):
    return torch.stack([(p.grad if gradient else p).reshape(p.size(0),-1) for p in params])


def project(x,u):
    return x-(x@u)@tr(u)


class Memory:
    def __init__(self,inputs,stage):
        self.inputs=inputs
        self.tasks=stage+1
        self.nbytes=sum(x.numel()*x.element_size() for x in inputs)


class Moment:
    def __init__(self,model,stage,book,rule,seed,plan):
        assert rule in ("mean","mixed")
        assert (book is None if not stage else book.tasks==stage)
        self.model,self.stage,self.seed,self.plan=model,stage,seed,plan
        self.shuffle=rule=="mixed"
        self.rate=plan["rate"]
        self.calls=0
        self.graph=None
        self.inputs=[] if not stage else book.inputs
        self.samples=defaultdict(int)
        self.updated={}
        self.sums={}
        self.handles=[]
        self.vectors=[]
        grouped=defaultdict(list)
        modules={m.weight:m for m in model.modules() if isinstance(m,(nn.Conv2d,nn.Linear))}
        for p in model.parameters():
            if p.ndim==1:
                self.vectors.append(p)
            else:
                assert p in modules and p.requires_grad
                grouped[p.reshape(p.size(0),-1).shape].append(p)
                if stage<4:
                    self.handles.append(modules[p].register_forward_pre_hook(self.observe))
        self.groups=list(grouped.values())
        assert sum(map(len,self.groups))==22
        sample=self.groups[0][0]
        self.metric=Metric(sample.device,sample.dtype)
        self.vector_rate=-self.rate*cubic(sample.new_ones(()))*(.25 if stage else 1.)
        self.total=torch.zeros(5,device=sample.device,dtype=torch.float64)
        self.peak=self.total.clone()
        self.early=self.total.clone()
        self.anchor=[]
        if stage:
            with torch.no_grad():
                self.anchor=[weights(ps)@u for ps,u in zip(self.groups,self.inputs,strict=True)]

    @torch.no_grad()
    def observe(self,module,args):
        # The author loop runs the new batch before any replay input.
        if self.calls<(self.plan["collect_epoch"]-1)*71 or self.calls>=1420 or not module.training:
            return
        p=module.weight
        if self.updated.get(p)==self.calls:
            return
        x=args[0].detach()
        assert x.size(0)==(40 if self.calls%71==70 else 128)
        z,n=input_sum(module,x)
        assert z.numel()==p.numel()//p.size(0)
        self.updated[p]=self.calls
        self.samples[p]+=n
        if p not in self.sums:
            self.sums[p]=z.double()
        else:
            self.sums[p].add_(z)

    def zero_grad(self):
        self.model.zero_grad(set_to_none=False)

    def kernel(self):
        stats=[]
        for i,ps in enumerate(self.groups):
            w=weights(ps)
            raw=weights(ps,True)
            if self.stage:
                u=self.inputs[i]
                g=project(raw,u)
            else:
                g=raw
            transpose=g.shape[-2]>g.shape[-1]
            z=tr(g).contiguous() if transpose else g
            step=-self.rate*(self.metric(z)@z)
            d=tr(step) if transpose else step
            if self.stage:
                d=project(d,u)
            y=w+d
            actual=y-w
            norm=inner(actual,actual)
            gs=inner(raw,raw)
            hg=inner(raw@u,raw@u) if self.stage else torch.zeros_like(norm)
            response=actual@u if self.stage else None
            leak=inner(response,response) if self.stage else torch.zeros_like(norm)
            stats.append(torch.cat((gs,hg,norm,leak,-inner(raw,actual)),dim=-1).reshape(-1,5))
            for p,x in zip(ps,y.unbind(0),strict=True):
                p.copy_(x.reshape_as(p))
        for p in self.vectors:
            p.add_(p.grad*self.vector_rate)
        g,h,d,e,v=torch.cat(stats).double().sum(0).unbind()
        report=torch.stack((h/g.clamp_min(1e-30),(e/d.clamp_min(1e-30)).sqrt(),d.sqrt(),v,
                            (v<0).double()))
        self.total.add_(report)
        self.peak.copy_(torch.maximum(self.peak,report))

    @torch.no_grad()
    def step(self,rate):
        if rate!=self.rate:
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
        for h in self.handles:
            h.remove()
        assert self.calls==1420
        self.graph=None
        labels=("coverage","response","norm","work","uphill")
        def values(row):
            return dict(zip(labels,row.tolist(),strict=True))
        avg,early,peak=values(self.total/self.calls),values(self.early),values(self.peak)
        assert all(math.isfinite(v) for obs in (avg,early,peak) for v in obs.values())
        assert peak["response"]<1e-4 and peak["uphill"]==0 and peak["coverage"]<=1.00001,peak
        error=0.
        count=0
        if self.stage:
            gap=[]
            for ps,u,b in zip(self.groups,self.inputs,self.anchor,strict=True):
                gap.append((weights(ps)@u-b).abs().amax())
            error=torch.stack(gap).max().item()
            assert error<1e-4,error
        bank=None
        if self.stage<4:
            assert len(self.sums)==len(self.samples)==22 and set(self.samples.values())=={9000}
            generator=torch.Generator().manual_seed(89317+self.seed*101+self.stage)
            out=[]
            for ps in self.groups:
                columns=[]
                for p in ps:
                    x=self.sums[p].cpu()/self.samples[p]
                    if self.shuffle:
                        x=x[torch.randperm(x.numel(),generator=generator)]
                        x=x*(torch.randint(2,x.shape,generator=generator)*2-1)
                    length=x.norm()
                    count+=int(length>0)
                    columns.append((x/length.clamp_min(1e-30)).to(p))
                out.append(torch.stack(columns)[:,:,None].contiguous())
            bank=Memory(out,self.stage)
        return bank,dict(steps=self.calls,stored=22,active=count,samples=sorted(set(self.samples.values())),
                         early=early,mean=avg,peak=peak,drift=error)
