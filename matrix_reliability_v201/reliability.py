"""Use repeatable direction strength to weight the two optimal rays."""
from pathlib import Path
import sys
import torch

root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"matrix_work_timing_v200"))
from timing import Operator as Blocks,Prior,Shift,Base,Signals,inner,tr,loop,original,unit,direction


def solve(g,r,h,scale,metric,repeat):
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
    # Minimize squared angle to the passive optimum plus rho times squared
    # angle to the active optimum. Only two unit vectors survive a step.
    rho=h if repeat else torch.ones_like(h)
    p=rho/(1.+rho)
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
    passive=torch.where(c<0.,(1.-c.square()).sqrt(),1.)
    residual=torch.where(zero,0.,t-after)
    stats=torch.cat((active.to(x),zero.to(x),inner(pre,x),-inner(pre,q),inner(u,x),-inner(u,q),
                     inner(pre,u),residual,h,t,c,after,main,p,cap,arc,p*arc,ng,
                     (passive-main).clamp_min(0.)*ng),-1)
    return (tr(u) if swap else u),stats.flatten(1)


class Operator(Blocks):
    columns=("fraction","cap","available","allocated","energy_norm","extra_cost")

    def __init__(self,model,stage,state,signals):
        Prior.__init__(self,model,stage,state,signals)
        self.repeat=state.rule=="repeat"
        self.memory=[]
        self.summary=[v.new_zeros(len(v),len(self.columns)) for v in self.audit]

    def distribute(self,i,g,r,h,a,b,w):
        return solve(g,r,h,self.scale,self.metric,self.repeat)


class Matrix(Shift):
    def __init__(self,model,task,state,stage,book):
        Base.__init__(self,model,task,state,stage,book)
        assert state.rule in ("repeat","equal")
        self.signals=Signals(model,stage,state)
        if stage:
            self.op=Operator(model,stage,state,self.signals)
