"""Accumulate short-side motion statistics over non-overlapping windows."""
from collections import defaultdict
import math
from pathlib import Path
import sys
import torch

from direction import Polynomial,allocate,sq,tr,step
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"matrix_channels_v172"))
from geometry import cubic
from update import flat,batch


class Bank:
    def __init__(self,blocks,tasks):
        self.blocks,self.tasks=blocks,tasks
        self.nbytes=sum(x.element_size()*x.numel() for x in blocks)


class Capacity:
    @torch.no_grad()
    def __init__(self,model,stage,book,rule,seed,plan):
        assert rule in ("uniform","scrambled","motion")
        assert (book is None if not stage else book.tasks==stage)
        self.model,self.stage,self.book=model,stage,book
        self.rule,self.plan=rule,plan
        self.rate=plan["rate"]
        self.graph=None
        self.calls=0
        self.windows=0
        groups=defaultdict(list)
        self.vectors=[]
        for p in model.parameters():
            if p.ndim==1:
                self.vectors.append(p)
            else:
                groups[tuple(flat(p).shape)].append(p)
        self.groups=list(groups.values())
        self.shapes=[(len(ps),m,n) for (m,n),ps in groups.items()]
        assert sum(map(len,self.groups))==22
        sample=self.groups[0][0]
        self.device=sample.device
        self.generator=torch.Generator(device=self.device).manual_seed(seed+stage*19501+22133)
        self.vector_rate=-self.rate*cubic(sample.new_ones(()))*(.25 if stage else 1.)
        self.poly=Polynomial(self.device,sample.dtype)
        self.b=[]
        self.limits=[]
        for i,shape in enumerate(self.shapes):
            if not stage or rule=="uniform":
                self.b.append(None)
                self.limits.append([1.,1.])
            else:
                b,low,high=allocate(book.blocks[i],rule=="scrambled",seed+57591*stage+i)
                self.b.append(b)
                self.limits.append([low,high])
        self.gram=[sample.new_zeros(k,m,m) for k,m,n in self.shapes]
        self.total=sample.new_zeros(6,dtype=torch.float64)
        self.early=self.total.clone()
        self.peak=self.total.clone()
        self.begin()

    def begin(self):
        self.probes=[]
        for ps,(k,m,n) in zip(self.groups,self.shapes,strict=True):
            omega=torch.randn(k,n,self.plan["width"],generator=self.generator,device=self.device)
            self.probes.append((omega,batch(ps)@omega))

    def seal(self):
        for ps,(omega,start),h in zip(self.groups,self.probes,self.gram,strict=True):
            d=batch(ps)@omega-start
            h.add_(d@tr(d))
        self.probes=[]
        self.windows+=1

    def zero_grad(self):
        self.model.zero_grad(set_to_none=False)

    def kernel(self):
        values=[]
        for ps,b in zip(self.groups,self.b,strict=True):
            g=batch(ps,True)
            w=batch(ps)
            d,ratio=step(g,b,self.poly,self.plan["target"]*self.rate/self.plan["rate"])
            y=w+d
            for p,x in zip(ps,y.unbind(0),strict=True):
                flat(p).copy_(x)
            diff=y-w
            cost=sq(diff)
            energy=sq(g)
            work=-(diff*g).sum((-2,-1),keepdim=True)
            values.append(torch.cat((cost,energy,work,ratio*energy),dim=-1).reshape(-1,4))
        for p in self.vectors:
            p.add_(p.grad*self.vector_rate)
        totals=torch.cat(values).double()
        d,g,w,h=totals.sum(0).unbind()
        v=torch.stack((d.sqrt(),w/(d*g).clamp_min(1e-48).sqrt(),w,h/g.clamp_min(1e-24),
                       (w<0).double(),(totals[:,2]<-1e-8).double().sum()))
        self.total.add_(v)
        self.peak.copy_(torch.maximum(self.peak,v))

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
        if self.calls%self.plan["window"]==0 or self.calls==1420:
            self.seal()
            if self.calls<1420:
                self.begin()

    @torch.no_grad()
    def finish(self):
        self.graph=None
        assert self.calls==1420 and self.windows==math.ceil(1420/self.plan["window"])
        labels=("norm","cos","work","relative_energy","uphill","negative")
        def read(row):
            values=dict(zip(labels,row.tolist(),strict=True))
            assert all(math.isfinite(v) for v in values.values())
            return values
        data=dict(steps=self.calls,stored=22,windows=self.windows,mean=read(self.total/self.calls),
                  early=read(self.early),peak=read(self.peak),
                  min_eigen=min(x[0] for x in self.limits),max_eigen=max(x[1] for x in self.limits))
        assert data["mean"]["work"]>0 and data["peak"]["uphill"]==0 and data["peak"]["negative"]==0
        bank=[]
        for i,h in enumerate(self.gram):
            m=h.size(-1)
            trace=h.diagonal(dim1=-2,dim2=-1).sum(-1)[:,None,None]
            a=h*(m/trace.clamp_min(1e-30))
            eye=torch.eye(m,dtype=h.dtype,device=h.device)
            a=torch.where(trace>1e-30,a,eye)
            if self.stage:
                a=(self.stage*self.book.blocks[i]+a)/(self.stage+1)
            assert (a.diagonal(dim1=-2,dim2=-1).mean(-1)-1).abs().max()<1e-4
            bank.append(a)
        return Bank(bank,self.stage+1),data
