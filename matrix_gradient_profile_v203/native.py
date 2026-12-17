"""Matrix rule using only parameters, their total gradients and optimizer state.

This module has no model, dataset, activation, label, or loss interface.
The leading axis batches independent matrices of equal shape.
"""
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"matrix_channels_v172"))
from geometry import Metric,inner,tr,cubic


def vec_unit(v):
    return v/v.norm(dim=-1,keepdim=True).clamp_min(1.e-20)


def unit(x):
    return x/inner(x,x).sqrt().clamp_min(1.e-20)


def center(x):
    return x-x.mean(-1,keepdim=True)


def exposure(g):
    return vec_unit(g.norm(dim=-2))


def solve(g,r,h,scale,metric):
    """Two feasible endpoints, interpolated on their metric-sphere geodesic."""
    swap=g.size(-2)>g.size(-1)
    x,q=(tr(g),tr(r)) if swap else (g,r)
    A=metric(x)
    y,v=A@x,A@q
    ng=inner(x,y).clamp_min(0.).sqrt()
    nr=inner(q,v).clamp_min(0.).sqrt()
    U=y/ng.clamp_min(1.e-20)
    V=v/nr.clamp_min(1.e-20)
    c=(inner(q,U)/nr.clamp_min(1.e-20)).clamp(-1.,1.)
    valid=(nr>1.e-15)&(ng>1.e-15)
    zero=(ng<=1.e-15)|(valid&(c<=-1.+1.e-6))
    cap=torch.where(valid,torch.minimum(h*scale,((1.+c)*.5).sqrt()),0.)
    p=h/(1.+h)
    start=c.clamp_min(0.).asin()
    arc=(cap.asin()-start).clamp_min(0.)
    t=torch.where((c<cap)&valid,torch.minimum((start+p*arc).sin(),cap),0.)
    active=(c<t)&valid
    ratio=((1.-t.square())/(1.-c.square()).clamp_min(1.e-8)).sqrt()
    z=torch.where(active,(U-c*V)*ratio+t*V,U)
    z=torch.where(zero,0.,z)
    pre,u=unit(y),unit(z)
    after=torch.where(valid,inner(q,z)/nr.clamp_min(1.e-20),0.)
    main=inner(x,z)/ng.clamp_min(1.e-20)
    residual=torch.where(zero,0.,t-after)
    stats=torch.cat((active.to(x),zero.to(x),inner(pre,x),-inner(pre,q),inner(u,x),-inner(u,q),
                     inner(pre,u),residual,h,t,c,after,main,p,cap,arc,p*arc),-1)
    return (tr(u) if swap else u),stats.flatten(1)


class Rule:
    columns=("active","zero","base_work","base_common","work","common","cos","violation",
             "coherence","target","before","after","main","fraction","cap","available",
             "allocated","response","overlap","change")

    @torch.no_grad()
    def __init__(self,w,mode,batches,prior=None):
        assert mode in ("origin","drift") and w.ndim==3 and batches>=1
        self.mode=mode
        self.scale=batches**(-.5)
        self.metric=Metric(w.device,w.dtype)
        self.current=torch.zeros_like(w[:,0,:])
        self.prior=prior
        if prior is not None:
            assert prior.shape==self.current.shape and not prior.requires_grad
            self.axis=vec_unit(prior)
            self.ref=center((w@self.axis.unsqueeze(-1)).squeeze(-1)) if mode=="drift" else None
            self.last=torch.zeros_like(w[:,:,0])

    def response(self,w):
        value=center((w@self.axis.unsqueeze(-1)).squeeze(-1))
        return value-self.ref if self.ref is not None else value

    @torch.no_grad()
    def update(self,w,g,lr,base,rms):
        assert g.shape==w.shape and lr>0 and base>0 and rms>0
        e=exposure(g)
        self.current.add_(e)
        length=lr/base*rms*w[0].numel()**.5
        if self.prior is None:
            # Match the short-side stack layout used by the common first task.
            x=tr(g).contiguous() if w.size(-2)>w.size(-1) else g
            d=-lr*(self.metric(x)@x)
            d=d*(length/inner(d,d).sqrt().clamp_min(1.e-20))
            return w+(tr(d) if w.size(-2)>w.size(-1) else d),None
        a=self.response(w)
        v=vec_unit(a)
        r=v.unsqueeze(-1)*self.axis.unsqueeze(-2)
        # Keep the previous unit direction only. The axis stays fixed within a task.
        h=(v*self.last).sum(-1).clamp(0.,1.)
        h=h*(a.norm(dim=-1)/length).clamp_max(1.)
        self.last.copy_(v)
        u,stats=solve(g,r,h[:,None,None],self.scale,self.metric)
        result=w-length*u
        extra=torch.stack((a.norm(dim=-1),(self.axis*e).sum(-1),
                           self.response(result).norm(dim=-1)-a.norm(dim=-1)),dim=-1)
        return result,torch.cat([stats,extra],dim=-1)

    @torch.no_grad()
    def export(self,calls):
        assert calls>0
        avg=self.current/calls
        return avg if self.prior is None else self.prior+avg


class MatrixOptimizer(torch.optim.Optimizer):
    """Eager reference interface, usable with an ordinary loss.backward() call."""
    def __init__(self,params,mode,batches,lr=.1,rms=.0002):
        super().__init__(params,dict(lr=lr))
        self.mode,self.batches,self.base,self.rms=mode,batches,lr,rms
        self.stage=0
        self.blocks={}
        self.count={}

    @torch.no_grad()
    def step(self,closure=None):
        loss=None
        if closure is not None:
            with torch.enable_grad():
                loss=closure()
        for group in self.param_groups:
            lr=group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim<=1:
                    p.add_(p.grad*(-lr*cubic(p.new_ones(()))*(.25 if self.stage else 1.)))
                    continue
                w=p.reshape(1,p.size(0),-1)
                if p not in self.blocks:
                    self.blocks[p]=Rule(w,self.mode,self.batches,self.state[p].get("profile"))
                    self.count[p]=0
                result,_=self.blocks[p].update(w,p.grad.reshape_as(w),lr,self.base,self.rms)
                p.copy_(result.view_as(p))
                self.count[p]+=1
        return loss

    @torch.no_grad()
    def finish_task(self):
        for p,block in self.blocks.items():
            self.state[p]["profile"]=block.export(self.count[p])
        self.blocks.clear()
        self.count.clear()
        self.stage+=1
