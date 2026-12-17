"""Separate a common direction from a contrast using only the current total gradient."""
from pathlib import Path
import sys
import torch

root=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(root),str(root/"matrix_gradient_profile_v203")]
from native import Metric,inner,tr,solve,Rule as Controls,MatrixOptimizer as Eager
from matrix_signed_metric_v209.optimizer import observe,merge,dot,mv,outer,unit


def factors(w,g,b):
    """Use the action of the data-free right Gram on the protected line b."""
    a=unit(mv(tr(g),mv(g,b)))
    diff=a-b
    overlap=dot(a,b)
    u=unit(a+b)
    v=unit(mv(w,diff))
    # At identical lines the contrast vanishes. At orthogonality the relative
    # orientation is undetermined. Disable the constraint in either case.
    eps=torch.finfo(w.dtype).eps**.5
    valid=(overlap>eps)&(dot(diff,diff)>eps**2)&(dot(v,v)>.5)&(dot(b,b)>.5)
    v=v*valid
    return v,u,overlap,valid


class Rule:
    columns=Controls.columns[:17]+("overlap","contrast","valid","history_mass","repeat")

    @torch.no_grad()
    def __init__(self,w,mode,batches,prior=None):
        assert mode in ("passive","active") and w.ndim==3 and batches>=1
        self.mode=mode
        self.metric=Metric(w.device,w.dtype)
        self.scale=batches**(-.5)
        self.prior=prior
        self.current=torch.zeros_like(w[:,0,:])
        if prior is not None:
            assert prior.shape==self.current.shape and not prior.requires_grad
            self.axis=unit(prior)
            self.mass=dot(prior,prior)
            self.last_v=torch.zeros_like(w[:,:,0])
            self.last_u=torch.zeros_like(self.current)

    @torch.no_grad()
    def export(self,calls):
        assert calls>0
        new=self.current/calls**.5
        return new if self.prior is None else merge(self.prior,new)

    @torch.no_grad()
    def update(self,w,g,lr,base,rms):
        assert w.shape==g.shape and lr>0 and base>0 and rms>0
        self.current.copy_(merge(self.current,observe(g)[3]))
        length=lr/base*rms*w[0].numel()**.5
        if self.prior is None:
            x=tr(g).contiguous() if w.size(-2)>w.size(-1) else g
            d=-lr*(self.metric(x)@x)
            d=d*(length/inner(d,d).sqrt().clamp_min(1.e-20))
            return w+(tr(d) if w.size(-2)>w.size(-1) else d),None
        v,u,c,valid=factors(w,g,self.axis)
        h=(dot(v,self.last_v)*dot(u,self.last_u)).clamp(0.,1.)
        self.last_u.copy_(u)
        self.last_v.copy_(v)
        confidence=h if self.mode=="active" else torch.zeros_like(h)
        direction,stats=solve(g,outer(v,u),confidence.unsqueeze(-1),self.scale,self.metric)
        sine=(1-c.square()).clamp(0.,1.).sqrt()
        extra=torch.cat((c,sine,valid.to(w),self.mass,h),-1)
        return w-length*direction,torch.cat((stats,extra),-1)


class MatrixOptimizer(Eager):
    """Use the same update in the ordinary PyTorch optimizer interface."""
    block=Rule

    @torch.no_grad()
    def step(self,closure=None):
        loss=None
        if closure is not None:
            with torch.enable_grad():
                loss=closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None and p.ndim>=2 and p not in self.blocks:
                    w=p.reshape(1,p.shape[0],-1)
                    self.blocks[p]=self.block(w,self.mode,self.batches,self.state[p].get("profile"))
                    self.count[p]=0
        super().step()
        return loss
