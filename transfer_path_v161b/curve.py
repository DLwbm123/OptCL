"""Differentiate the endpoint through a fixed sequence of two-sided rotations."""
import math
import torch
from orbit import Orbit,skew


def apply(params,entry,w,k,deg,block):
    space=Orbit(params,w-entry,block)
    motion,residual=space.change(k,deg)
    return w+motion.to(w.dtype),residual


def norms(x):
    return x.flatten(1).norm(dim=1)[:,None,None]


def transverse(g,base):
    r=norms(base)
    u=base/r.clamp_min(1.e-25)
    x=skew(g)
    x=x-(x*u).sum((1,2),keepdim=True)*u
    # The angular perturbation has per-block derivative r times its unit tangent.
    # Remove numerical residue from collinear and null directions.
    x=x-(x*u).sum((1,2),keepdim=True)*u
    return torch.where(norms(x)>norms(g)*1.e-12,x*r,0.)


class Curve:
    def __init__(self,params,entry,start,steps,block):
        assert len(steps)>0
        self.params=params
        self.entry=entry
        self.start=start
        self.block=block
        self.keys=[k.detach().requires_grad_(True) for k,_ in steps]
        self.angles=[a for _,a in steps]
        self.n=len(self.keys[0])
        self.base=torch.cat([k.detach() for k in self.keys])
        self.radius=norms(self.base)
        self.end=start
        for k,a in zip(self.keys,self.angles):
            self.end,_=apply(params,entry,self.end,k,a,block)

    def pullback(self,g):
        derivatives=torch.autograd.grad(self.end,self.keys,grad_outputs=g.to(self.end.dtype),
                                        retain_graph=True)
        return transverse(-torch.cat(derivatives),self.base)

    def move(self,tangent,phi):
        # Reproject after the scalar dual solve. Collinear or zero blocks do not turn.
        r=self.radius
        unit=self.base/r.clamp_min(1.e-25)
        d=skew(tangent)
        d=d-(d*unit).sum((1,2),keepdim=True)*unit
        length=norms(d)
        active=(length>1.e-12)&(r>1.e-12)
        # A subunit solution moves less. The derivative at zero is r*d.
        angle=math.radians(phi)*length.clamp_max(1.)
        new=self.base*angle.cos()+r*d/length.clamp_min(1.e-25)*angle.sin()
        updated=torch.where(active,new,self.base)
        err=float((norms(updated)-r).abs().max())
        assert err<1.e-9 and torch.isfinite(updated).all()
        return updated.split(self.n),err

    @torch.no_grad()
    def path(self,direction,phi):
        rotations,error=self.move(direction,phi)
        w=self.start
        for k,a in zip(rotations,self.angles):
            w,residual=apply(self.params,self.entry,w,k,a,self.block)
            yield w,a,residual,error
