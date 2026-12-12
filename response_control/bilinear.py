"""Finite response constraints on both sides of the actual trainable map.

The persistent state consists only of two spans per layer. After a dense or
factored optimizer step, enforce the old bilinear measurements at the new point.
"""
from dataclasses import dataclass
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F


@contextmanager
def precise():
    tf32=torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32=tf32


def measure(logits,targets,ce=False):
    z=logits.float()
    if ce:
        return F.cross_entropy(z,targets)
    target=targets[:,None]
    return (z.scatter(1,target,-torch.inf).logsumexp(1)-z.gather(1,target).flatten()).mean()


def gradients(layers,closure,factored):
    """For factors, take derivatives with respect to the represented linear map."""
    calls={}
    def capture(layer,args,result):
        if layer in calls:
            raise ValueError("each module must be called exactly once on the panel")
        calls[layer]=(args[0].detach(),result)
    handles=[layer.register_forward_hook(capture) for layer in layers] if factored else []
    try:
        with torch.enable_grad():
            loss=closure()
            targets=[calls[l][1] if factored else l.weight for l in layers]
            derivs=torch.autograd.grad(loss,targets)
        if not torch.isfinite(loss):
            raise ArithmeticError("invalid training probe")
        for layer,g in zip(layers,derivs):
            if factored:
                x=calls[layer][0]
                yield g.flatten(0,-2).float().T@x.flatten(0,-2).float()
            else:
                yield g.flatten(1).float()
    finally:
        for handle in handles:
            handle.remove()


def union(a,b):
    """Complete to the prescribed width when two directions coincide."""
    x=b if a is None else torch.cat((a,b),dim=1)
    if x.shape[1]>=x.shape[0]:
        return torch.eye(x.shape[0],device=x.device,dtype=torch.float32)
    return torch.linalg.qr(x.double(),mode="reduced")[0].float()


@dataclass
class Pair:
    v:torch.Tensor
    u:torch.Tensor

    @property
    def nbytes(self):
        return self.v.nbytes+self.u.nbytes


def update(history,g,width,random):
    dim=min(*g.shape,width)
    if random:
        v=g.new_empty((g.shape[0],dim)).normal_()
        u=g.new_empty((g.shape[1],dim)).normal_()
    else:
        left,_,right=torch.svd_lowrank(g,q=min(*g.shape,dim+8),niter=2)
        v,u=left[:,:dim],right[:,:dim]
    prev=(history.v,history.u) if history is not None else (None,None)
    record=Pair(union(prev[0],v),union(prev[1],u))
    covered=(record.v.T@g@record.u).square().sum()/g.square().sum().clamp_min(1e-30)
    return record,covered


class Dense:
    def __init__(self,layer,store,mode):
        if not isinstance(layer,(nn.Conv2d,nn.Linear)) or getattr(layer,"groups",1)!=1:
            raise ValueError("ordinary convolutions or linear layers only")
        self.weight=layer.weight
        self.fixed=self.weight.detach().flatten(1).clone()
        self.v,self.u=store.v,store.u
        self.input_only=mode=="input"

    def apply(self,audit):
        w=self.weight.flatten(1)
        d=w-self.fixed
        if self.input_only:
            remove=(d@self.u)@self.u.T
        else:
            remove=(self.v@(self.v.T@(d@self.u)))@self.u.T
        # Direct assignment avoids accumulated rounding from a second subtraction.
        self.weight.copy_((self.fixed+(d-remove)).view_as(self.weight))
        if audit:
            current=self.weight.flatten(1)-self.fixed
            top=d.norm().clamp_min(1.e-12)
            block=current@self.u
            leak=(block if self.input_only else self.v.T@block).norm()/top
            return torch.stack((leak,current.norm()/top,remove.norm()/top,
                                torch.ones_like(top)))[None]


def product2(left,right):
    """Square Frobenius norm of a low-rank product from its two small Grams."""
    return ((left.mT@left)*(right@right.mT)).sum((-2,-1)).clamp_min(0.)


def difference(b,a,b0,a0):
    return torch.cat((b-b0,b0),dim=-1),torch.cat((a,a-a0),dim=-2)


def pad_bases(bases):
    size=max(x.shape[1] for x in bases)
    return torch.stack([F.pad(x,(0,size-x.shape[1])) for x in bases])


def transport(a,b,a0,b0,ia,ib,u,v,mode):
    da,db=a-a0,b-b0
    left=da-(da@u)@u.mT
    right=db-v@(v.mT@db)
    if mode!="factor":
        left=(ib@b)@left
        right=right@(a@ia)
    if mode=="input":
        right=torch.zeros_like(right)
    a2=product2(b0,left)+product2(right,a0)
    c2=product2(right,left)
    radius2=product2(*difference(b,a,b0,a0))
    # Largest common factor in [0,1] with a2*t^2 + c2*t^4 <= radius2.
    div=a2+torch.sqrt(a2.square()+4.*c2*radius2)
    scale=torch.where(a2+c2<=radius2,torch.ones_like(a2),
                      torch.sqrt((2.*radius2/div.clamp_min(1.e-30)).clamp(0.,1.)))
    return a0+left*scale[:,None,None],b0+right*scale[:,None,None],scale


class Products:
    def __init__(self,layers,records,mode):
        self.layers=layers
        self.mode=mode
        self.a0,self.b0=self.factors()
        self.u=pad_bases([union(x.u,a.T) for a,x in zip(self.a0,records)])
        self.v=pad_bases([union(x.v,b) for b,x in zip(self.b0,records)])
        self.ia=torch.linalg.pinv(self.a0.double()).float()
        self.ib=torch.linalg.pinv(self.b0.double()).float()
        r=self.a0.shape[1]
        ident=torch.eye(r,device=self.a0.device)
        err=max((self.a0@self.ia-ident).abs().max().item(),
                (self.ib@self.b0-ident).abs().max().item())
        if not err<1.e-4:
            raise ValueError("task-start factors must have full numerical rank")

    def factors(self):
        return tuple(torch.stack([getattr(l,k).detach() for l in self.layers]) for k in ("a","b"))

    def apply(self,audit):
        a,b=self.factors()
        p,q,t=transport(a,b,self.a0,self.b0,self.ia,self.ib,self.u,self.v,self.mode)
        torch._foreach_copy_([l.a for l in self.layers],list(p.unbind()))
        torch._foreach_copy_([l.b for l in self.layers],list(q.unbind()))
        if audit:
            left,right=difference(q,p,self.b0,self.a0)
            limit=product2(*difference(b,a,self.b0,self.a0)).sqrt().clamp_min(1.e-12)
            projected=left if self.mode=="input" else self.v.mT@left
            leak=product2(projected.double(),(right@self.u).double()).sqrt()/limit
            movement=product2(left,right).sqrt()/limit
            repair=product2(*difference(q,p,b,a)).sqrt()/limit
            return torch.stack((leak,movement,repair,t),1)


class Bilinear:
    """Call start() for each task, commit() after a proposed step and finish() at its end."""
    def __init__(self,layers,width=16,mode="coupled"):
        layers=tuple(layers)
        if not layers or width<1 or mode not in ("coupled","ce","random","factor","input","epoch"):
            raise ValueError("invalid measurement")
        self.factored=hasattr(layers[0],"a")
        if not self.factored and mode=="factor":
            raise ValueError("factor control applies only to products")
        ps=[p for l in layers for p in ((l.a,l.b) if self.factored else (l.weight,))]
        if len(set(map(id,ps)))!=len(ps) or len(set(p.device for p in ps))!=1 or any(
                not p.requires_grad or p.dtype!=torch.float32 for p in ps):
            raise ValueError("fixed, non-overlapping writable FP32 matrices required")
        self.device=ps[0].device
        self.layers=layers
        self.width=width
        self.mode=mode
        self.history=[None]*len(layers)
        self.steps=None
        self.count=0

    @property
    def memory_bytes(self):
        return sum(x.nbytes for x in self.history if x is not None)

    @torch.no_grad()
    def start(self):
        if self.steps is not None:
            raise RuntimeError("unclosed task")
        self.steps=[]
        if not self.count:
            return
        with precise():
            if self.factored:
                groups={}
                for layer,x in zip(self.layers,self.history):
                    key=(layer.a.shape,layer.b.shape)
                    groups.setdefault(key,[]).append((layer,x))
                for items in groups.values():
                    ls,rs=zip(*items)
                    self.steps.append(Products(ls,rs,self.mode))
            else:
                self.steps=[Dense(l,x,self.mode) for l,x in zip(self.layers,self.history)]

    @torch.no_grad()
    def commit(self,audit=False):
        if self.steps is None:
            raise RuntimeError("call start first")
        if not self.steps:
            return {}
        with precise():
            reports=[mapping.apply(audit) for mapping in self.steps]
        if not audit:
            return {}
        scores=torch.cat(reports)
        v=torch.stack((scores[:,0].max(),scores[:,1].max(),scores[:,2].mean(),
                       scores[:,3].min(),(scores[:,3]<.999999).double().mean()))
        return dict(zip(("leakage","radius","relative_change","min_scale","capped"),v.tolist()))

    @torch.no_grad()
    def finish(self,closure,seed,remember=True):
        if self.steps is None:
            raise RuntimeError("call start first")
        self.steps=None
        self.count+=1
        if not remember:
            return {}
        devices=[self.device.index] if self.device.type=="cuda" else []
        result=[]
        with precise(),torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            for i,g in enumerate(gradients(self.layers,closure,self.factored)):
                self.history[i],ratio=update(self.history[i],g,self.width,self.mode=="random")
                result.append(ratio)
        ratios=torch.stack(result)
        if len(result)!=len(self.layers) or not torch.isfinite(ratios).all():
            raise ArithmeticError("historical derivative must be finite")
        return dict(coverage=ratios.mean().item(),min_coverage=ratios.min().item())
