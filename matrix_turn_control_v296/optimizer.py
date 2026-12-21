"""A conditional control for turning the gradient-orthogonal component."""
from pathlib import Path
import sys
import math
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_contrast_gram_v274.optimizer import (
    ContrastMetric,AdaptiveMetric,inner,unit,gradient,turn,
)


def center(z):
    return z-z.mean(0,keepdim=True)


def project_out(x,axes):
    for _ in range(2):
        x=center(x)
        for u in axes:
            x=x-inner(x,u)*u
    return x


def basis(x,axes):
    y=project_out(x,axes)
    return torch.where(y.norm()>1.e-9*x.norm().clamp_min(1.e-24),unit(y),0.)


def rotate(w,g,d,target,h):
    """Keep common translation, norm, work, displacement from d, and final centered norm."""
    axes=[]
    for val in (g.double(),d.double(),w.double()):
        axes.append(basis(val,axes))
    goal=target.double()
    movable=project_out(goal,axes)
    r=movable.norm()
    k=basis(h.double(),axes)
    # Rotate in the free subspace, using no random numbers or examples.
    probe=movable.roll(1,dims=1)
    ortho=project_out(probe,[*axes,k])
    tangent=unit(ortho)
    unique=(r>1.e-8*goal.norm()) & (ortho.norm()>1.e-8*r) & (k.norm()>.5)
    alt=goal-movable+r*tangent
    output=torch.where(unique,alt.to(w),target)
    err=inner(tangent,k).abs()
    return output,unique,torch.where(unique,err,0.),r


class TurnControl(ContrastMetric):
    gram_fields=("steps","valid","active","changed","before","targeted","control","difference",
                 "peak_length","peak_work","peak_turn","peak_common","peak_radial",
                 "peak_orthogonal","peak_uphill")

    def _local(self,w,g,h,radius,s,cfg):
        if "record" not in s:
            return super()._local(w,g,h,radius,s,cfg)
        proposal,d,cost=AdaptiveMetric._local(self,w,g,h,radius,s,cfg)
        score,v=gradient(w)
        target,valid,active,angle=turn(g,d,v,math.radians(cfg["turn_degrees"]))
        alt,changed,err,_=rotate(w,g,d,target,v)
        step=torch.where(active,alt,d)
        x=w+step-w
        t=w+target-w
        n,a=unit(g),unit(v)
        scale=proposal.norm().clamp_min(1.e-24)
        old=inner(a,d)/scale
        direct=inner(a,t)/scale
        held=inner(a,x)/scale
        r=s["record"]
        r[:8].add_(torch.stack([torch.ones_like(score),valid,active,active & changed,
                                old.clamp_min(0.),direct.clamp_min(0.),held.clamp_min(0.),
                                (x-t).norm()/scale]))
        gap=(x-t).double()
        norm=(center(w.double()+x.double()).norm()-center(w.double()+t.double()).norm()).abs()
        peaks=torch.stack([(x.norm()-t.norm()).abs()/scale,inner(n,x-t).abs()/scale,
                           ((x-d).norm()-(t-d).norm()).abs()/scale,
                           gap.mean(0).norm()*math.sqrt(x.size(0))/scale,norm/scale,err,
                           inner(n,x).clamp_min(0.)/scale])
        r[8:].copy_(torch.maximum(r[8:],peaks.to(w)))
        return proposal,step,cost
