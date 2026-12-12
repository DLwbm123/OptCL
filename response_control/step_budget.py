"""Constrain the *actual* optimizer step at a shared first-order and length budget.

Each step keeps the base optimizer's internal state untouched. The only pass over
a training panel builds the next task's input spans. A step needs no extra VJP.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .budget import solve, evaluate, obstruction
from .bilinear import precise, union


def aggregate(layer, value, classes, count, lengths):
    """One input key per class from a single class-major training panel."""
    x=value.detach().float()
    if len(x)!=classes*count:
        raise ValueError("expect a complete class-major panel")
    if isinstance(layer,nn.Conv2d):
        if layer.groups!=1 or layer.padding_mode!="zeros":
            raise ValueError("need an ordinary zero-padded convolution")
        x=x.view(classes,count,*x.shape[1:]).mean(1)
        key=F.unfold(x,layer.kernel_size,dilation=layer.dilation,padding=layer.padding,
                     stride=layer.stride).mean(2)
    else:
        if x.ndim==3:
            if lengths is None or len(lengths)!=len(x):
                raise ValueError("the last non-padding position is needed")
            x=x[torch.arange(len(x),device=x.device),lengths-1]
        key=x.view(classes,count,-1).mean(1)
    return key.T.contiguous()


@torch.no_grad()
def remember(layers,history,observe,classes,count,lengths,seed,random):
    found={}
    def capture(layer,args):
        if layer in found:
            raise ValueError("a layer was called twice")
        found[layer]=aggregate(layer,args[0],classes,count,lengths)
    handles=[layer.register_forward_pre_hook(capture) for layer in layers]
    try:
        observe()
    finally:
        for h in handles:
            h.remove()
    if len(found)!=len(layers):
        raise RuntimeError("incomplete key collection")
    out=[]
    coverage=[]
    for i,(l,prior) in enumerate(zip(layers,history)):
        k=found[l]
        v=k
        if random:
            gen=torch.Generator(device=k.device).manual_seed(seed*100+i)
            v=torch.randn(k.shape,generator=gen,device=k.device)
        u=union(prior,v)
        coverage.append((u.T@k).square().sum()/k.square().sum().clamp_min(1.e-30))
        out.append(u)
    vals=torch.stack(coverage)
    if not bool(torch.isfinite(vals).all()):
        raise FloatingPointError("invalid coverage")
    return out,dict(minimum=vals.min().item(),coverage=vals.mean().item())


class Dense:
    def __init__(self,layer,u):
        self.u=u
        if layer.weight[0].numel()!=u.shape[0]:
            raise ValueError("the stored span must use the flattened layer input")

    def __call__(self,x):
        y=x.reshape(-1,self.u.shape[0])
        return ((y@self.u)@self.u.T).view_as(x)


class Product:
    """Orthogonal projection onto the row space of (X,Y) -> (B X + Y A) U."""
    def __init__(self,a,b,u,separate=False):
        self.a,self.b,self.u=a,b,u
        self.separate=separate
        self.na=a.numel()
        r=a.shape[0]
        c=a.double()@u.double()
        if u.shape[1]<r:
            raise ValueError("insufficient input span")
        self.c=c.to(a)
        if not separate:
            l,V=torch.linalg.eigh(b.double().T@b.double())
            k,W=torch.linalg.eigh(c@c.T)
            if min(l[0].item()/max(l[-1].item(),1.e-30),k[0].item()/max(k[-1].item(),1.e-30))<1.e-10:
                raise ValueError("entry factors must have full observable rank")
            self.V,self.W=V.to(a),W.to(a)
            self.inv=(l[:,None]+k[None,:]).reciprocal().to(a)

    def unpack(self,x):
        return x[:,:self.na].reshape(-1,*self.a.shape),x[:,self.na:].reshape(-1,*self.b.shape)

    def __call__(self,x):
        X,Y=self.unpack(x)
        q=X@self.u
        if not self.separate:
            rhs=self.b.T@Y-q@self.c.T
            K=self.V@(((self.V.T@rhs@self.W)*self.inv)@self.W.T)
            q=q+K@self.c
            Y=Y-self.b@K
        return torch.cat(((q@self.u.T).flatten(1),Y.flatten(1)),1)

    def energy(self,x):
        X,Y=self.unpack(x[None])
        q=X@self.u
        tangent=self.b@q+Y@self.c
        curvature=Y@q
        return torch.stack([v.square().sum(dtype=torch.float64) for v in
                            (tangent,curvature,tangent+curvature)])


def gram(x):
    """Accumulate short FP32 block dots into a small FP64 matrix."""
    u=F.pad(x,(0,(-x.shape[1])%256)) if x.shape[1]%256 else x
    z=u.view(len(x),-1,256).transpose(0,1)
    return (z@z.mT).sum(0,dtype=torch.float64)


def blend(p,f,coef):
    a,b=coef
    x=p[0].mul(a[0])
    if a[1]:
        x.add_(p[1],alpha=a[1])
    x.add_(p[2],alpha=a[2]).add_(f[0],alpha=b[0]).add_(f[2],alpha=b[2])
    return x


def flatten(seq):
    return torch.cat([p.detach().view(-1) for p in seq])


class Step:
    def __init__(self,layers,history,mode):
        self.factored=hasattr(layers[0],"a")
        self.mode=mode
        self.maps=[]
        self.params=[]
        self.widths=[]
        for l,u in zip(layers,history):
            if self.factored:
                ps=[l.a,l.b]
                self.maps.append(Product(l.a.detach().clone(),l.b.detach().clone(),u,mode=="factor"))
            else:
                ps=[l.weight]
                self.maps.append(Dense(l,u))
            self.params.extend(ps)
            self.widths.append(sum(p.numel() for p in ps))
        self.sizes=[p.numel() for p in self.params]
        self.entry=flatten(self.params)
        self.prior=None

    def project(self,x):
        return torch.cat([op(v) for op,v in zip(self.maps,x.split(self.widths,1))],1)

    def parts(self,p,f):
        return torch.stack([torch.stack((gram(v),gram(w)))
                            for v,w in zip(p.split(self.widths,1),f.split(self.widths,1))])

    def before(self,*args):
        if self.prior is not None:
            raise RuntimeError("incomplete optimizer step")
        self.prior=flatten(self.params)

    @torch.no_grad()
    def after(self,audit=False):
        if self.prior is None:
            raise RuntimeError("missing optimizer step start")
        old=self.prior
        self.prior=None
        d=flatten(self.params).sub_(old)
        c=old-self.entry
        g=flatten(p.grad for p in self.params)
        raw=torch.stack([d,c,g])
        p=self.project(raw)
        f=raw-p
        del raw
        separate=self.mode=="local"
        keep=self.mode!="free"
        past=self.mode!="step"
        if separate or audit:
            stats=self.parts(p,f).cpu().numpy()
            allstats=stats.sum(0)
        else:
            allstats=torch.stack((gram(p),gram(f))).cpu().numpy()
        coeff,t=solve(allstats.tolist(),keep,past)
        if separate:
            sub=[solve(z.tolist(),keep,past) for z in stats]
            x=torch.cat([blend(a,b,q[0]) for a,b,q in
                         zip(p.split(self.widths,1),f.split(self.widths,1),sub)])
        else:
            x=blend(p,f,coeff)
        write=old+x
        torch._foreach_copy_(self.params,[z.view_as(r) for z,r in zip(write.split(self.sizes),self.params)])
        if not audit:
            return {}
        live=flatten(self.params)
        if not torch.equal(live,write):
            raise RuntimeError("write failure")
        step=live-old
        actual=live-self.entry
        point=step if not past else actual
        written=self.project(point[None])[0]
        distance=d-step
        change=self.project(distance[None])[0]
        reference=p[0]+p[1] if past else p[0]
        sq=lambda x: x.square().sum(dtype=torch.float64)
        norm2=sq(d).clamp_min(1.e-30)
        gg=sq(g).clamp_min(1.e-30)
        err=(distance*g).sum(dtype=torch.float64).abs()/(norm2*gg).sqrt()
        gained=sq(reference)-sq(written)
        drop=sq(distance)
        bound=2*drop+sq(change)
        scale=(norm2+sq(reference)).clamp_min(1.e-30)
        values=torch.stack((err,(sq(step)/norm2).sqrt(),(drop/norm2).sqrt(),
                            (gained-bound)/scale,gained/scale,drop/scale,
                            (sq(step-x)/norm2).sqrt(),(g*d).sum(dtype=torch.float64)/(norm2*gg).sqrt()))
        local=sum(evaluate(z,solve(z.tolist(),keep,past)[0],past)[0] for z in stats)
        optimal=evaluate(allstats,coeff,past)[0]
        better=(local-optimal)/float(scale)
        diag=dict(zip(("gain_error","radius","correction","slack","improvement","distance",
                       "rounding","alignment"),values.tolist()))
        diag.update(flexible=better,root=t)
        blocked,floor=obstruction(allstats,past)
        diag.update(blocked=blocked,lower=floor/float(scale),
                    leftover=float(sq(written)/scale))
        if self.factored:
            def energies(vector):
                return torch.stack([op.energy(v) for op,v in zip(self.maps,vector.split(self.widths))]).sum(0)
            first,last=energies(c+d),energies(actual)
            before,after=first.tolist(),last.tolist()
            diag.update(tangent_before=before[0],tangent_after=after[0],quadratic=after[1],
                        action_before=before[2],action_after=after[2])
        if not all(np.isfinite(z) for z in diag.values()):
            raise ArithmeticError("nonfinite verification")
        return diag


class Controller:
    """Install on a base optimizer after each new task's initial setup."""
    def __init__(self,layers,mode="joint"):
        self.layers=tuple(layers)
        if mode not in ("joint","local","free","step","random","factor") or not self.layers:
            raise ValueError("unsupported mode")
        self.mode=mode
        self.history=[None]*len(self.layers)
        ps=[p for l in self.layers for p in ((l.a,l.b) if hasattr(l,"a") else (l.weight,))]
        if len(ps)!=len(set(map(id,ps))) or any(p.dtype!=torch.float32 or not p.requires_grad for p in ps):
            raise ValueError("need disjoint trainable matrices")
        self.handle=None
        self.tasks=0

    def start(self,opt,interval):
        if self.handle is not None:
            raise RuntimeError("task not finished")
        self.interval=interval
        self.count=0
        self.checks=[]
        self.handle=[]
        if not self.tasks:
            return
        with precise():
            self.proposal=Step(self.layers,self.history,self.mode)
        self.handle=[opt.register_step_pre_hook(self.proposal.before),
                     opt.register_step_post_hook(self.after)]

    def after(self,*args):
        self.count+=1
        audit=self.count%self.interval==0
        with precise():
            stats=self.proposal.after(audit)
        if audit:
            self.checks.append(stats)

    @property
    def memory_bytes(self):
        return sum(x.nbytes for x in self.history if x is not None)

    def finish(self,observe,classes,count,lengths,seed,save):
        if self.handle is None:
            raise RuntimeError("no active task")
        for token in self.handle:
            token.remove()
        self.handle=self.proposal=None
        self.tasks+=1
        if not save:
            return {}
        with precise():
            self.history,summary=remember(self.layers,self.history,observe,classes,count,lengths,
                                          seed,self.mode=="random")
        return summary
