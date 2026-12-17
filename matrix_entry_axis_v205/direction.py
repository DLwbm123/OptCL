"""Constrain signed motion on an axis estimated at the task transition.

The interface has no activation, label, model, or memory-buffer inputs.
"""
from pathlib import Path
import sys
import torch

root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"matrix_gradient_profile_v203"))
from native import Rule as Base,MatrixOptimizer as Eager,vec_unit,center,exposure,solve


def apply(w,q):
    return (w@q.unsqueeze(-1)).squeeze(-1)


class Rule(Base):
    columns=Base.columns[:17]+("response","overlap","change","ready","positive",
                               "entry","overshoot","consistency")

    @torch.no_grad()
    def __init__(self,w,mode,batches,prior=None):
        assert mode in ("level","entry") and int(batches)==batches
        super().__init__(w,"drift",batches,prior)
        self.mode=mode
        self.batches=batches
        if prior is not None:
            # Base.last starts at zero. It now holds a sum, not the last response.
            self.total=w.new_zeros(len(w))
            self.seen=w.new_zeros(())

    def project(self,w,v):
        response=center(apply(w,self.axis))
        if self.mode=="entry":
            response=response-self.ref
        return (v*response).sum(-1)

    @torch.no_grad()
    def update(self,w,g,lr,base,rms):
        if self.prior is None:
            return super().update(w,g,lr,base,rms)
        assert g.shape==w.shape and lr>0 and base>0 and rms>0
        length=lr/base*rms*w[0].numel()**.5
        e=exposure(g)
        self.current.add_(e)
        # This condition lives on the device, including under CUDA graph replay.
        ready=self.seen>=self.batches
        obs=-center(apply(g,self.axis))
        self.last.add_(obs*(~ready))
        self.total.add_(obs.norm(dim=-1)*(~ready))
        self.seen.add_(1.)
        v=vec_unit(self.last)
        s=self.project(w,v)
        positive=ready & (s>0)
        h=(s/length).clamp(0.,1.)*positive
        r=(v*positive.unsqueeze(-1)).unsqueeze(-1)*self.axis.unsqueeze(-2)
        u,stats=solve(g,r,h[:,None,None],self.scale,self.metric)
        result=w-length*u
        after=self.project(result,v)
        overshoot=(after-s.clamp_min(0.)-length*(~positive)).clamp_min(0.)*ready
        extra=torch.stack((s,(self.axis*e).sum(-1),after-s,ready.expand_as(s).to(s),
                           positive.to(s),(v*self.ref).sum(-1),overshoot,
                           self.last.norm(dim=-1)/self.total.clamp_min(1.e-20)),dim=-1)
        return result,torch.cat([stats,extra],dim=-1)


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
