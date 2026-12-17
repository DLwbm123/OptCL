"""Place each layer's signed update between two feasible rays using past work."""
from pathlib import Path
import sys
import torch

root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"matrix_progress_via_shift_v198"))
from progress import Operator as Prior,Shift,Base,Signals,inner,tr,loop,original,unit,direction


def rank_weight(ng,window):
    """Fraction of strictly larger past costs plus half of ties and unobserved slots."""
    cost=ng.flatten(1)
    score=(window>cost).to(ng)+.5*((window==cost)|(window<0)).to(ng)
    weight=score.mean(1,keepdim=True).unsqueeze(2)
    window.copy_(torch.cat([window[:,1:],cost],dim=1))
    return weight


def solve(g,r,h,scale,metric,window,quiet):
    swap=g.size(-2)>g.size(-1)
    x,q=(tr(g),tr(r)) if swap else (g,r)
    A=metric(x)
    y,v=A@x,A@q
    ng=inner(x,y).clamp_min(0.).sqrt()
    nr=inner(q,v).clamp_min(0.).sqrt()
    U=y/ng.clamp_min(1.e-20)
    V=v/nr.clamp_min(1.e-20)
    c=(inner(q,U)/nr.clamp_min(1.e-20)).clamp(-1.,1.)
    low=rank_weight(ng,window)
    p=low if quiet else 1.-low
    valid=(nr>1.e-15)&(ng>1.e-15)
    zero=(ng<=1.e-15)|(valid&(c<=-1.+1.e-6))
    cap=torch.where(valid,torch.minimum(h*scale,((1.+c)*.5).sqrt()),0.)
    # Only the additional arc beyond the passive optimum is distributed.
    start=c.clamp_min(0.)
    arc=(cap.asin()-start.asin()).clamp_min(0.)
    t=torch.where((c<cap)&valid,(start.asin()+p*arc).sin().clamp_max(cap),0.)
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
                     inner(pre,u),residual,h,t,c,after,main,low,p,cap,arc,p*arc,ng,p*ng,
                     (passive-main).clamp_min(0.)*ng),-1)
    return (tr(u) if swap else u),stats.flatten(1)


class Operator(Prior):
    columns=("quiet","fraction","cap","available","allocated","energy_norm","weighted","extra_cost")

    def __init__(self,model,stage,state,signals):
        super().__init__(model,stage,state,signals)
        self.quiet=state.rule=="quiet"
        self.memory=[ps[0].new_full((len(ps),state.batches),-1.) for ps in self.groups]
        self.summary=[v.new_zeros(len(v),len(self.columns)) for v in self.audit]

    def distribute(self,i,g,r,h,a,b,w):
        return solve(g,r,h,self.scale,self.metric,self.memory[i],self.quiet)

    def kernel(self):
        values,probes=[],[]
        for i,(ps,audit,hist,extra) in enumerate(zip(self.groups,self.audit,self.history,self.extra,strict=True)):
            w=torch.stack([p.reshape(p.size(0),-1) for p in ps])
            g=torch.stack([p.grad.reshape(p.size(0),-1) for p in ps])
            a=torch.stack([self.capture.current[p] for p in ps])
            b=torch.stack([self.capture.other[p] for p in ps])
            r,h=direction(w,a,b,hist)
            u,stats=self.distribute(i,g,r,h,a,b,w)
            probes.append(stats)
            audit.add_(stats[:,:7].double())
            extra.add_(stats[:,8:13].double())
            self.summary[i].add_(stats[:,13:].double())
            nominal=self.rate/self.plan["rate"]*self.plan["target"]*w[0].numel()**.5
            updated=w-nominal*u
            for p,value in zip(ps,updated.unbind(0),strict=True):
                p.copy_(value.view_as(p))
            d=updated-w
            values.append(torch.cat([inner(d,d),inner(g,g),-inner(g,d)],-1).flatten(1))
        for p in self.vectors:
            p.add_(p.grad*self.vector_rate)
        allstats=torch.cat(probes)
        extremes=torch.stack([allstats[:,7].max(),-allstats[:,4].min()])
        self.bound.copy_(torch.maximum(self.bound,extremes.double()))
        a,b,c=torch.cat(values).double().sum(0).unbind()
        cos=c/(a*b).clamp_min(1.e-48).sqrt()
        record=torch.stack([a.sqrt(),cos,cos,(b>0).double(),(c<0).double(),c,c])
        self.total.add_(record)
        self.peak.copy_(torch.maximum(self.peak,record))

    def finish(self):
        data=super().finish()
        cols=self.columns
        extra={p:dict(zip(cols,row,strict=True)) for ps,z in zip(self.groups,self.summary,strict=True)
               for p,row in zip(ps,(z/self.calls).tolist(),strict=True)}
        for p,d in zip((p for p in self.model.parameters() if p.ndim>1),data["parts"],strict=True):
            d.update(extra[p])
        data["work_bytes"]=sum(t.nbytes for t in self.memory)
        return data


class Matrix(Shift):
    def __init__(self,model,task,state,stage,book):
        Base.__init__(self,model,task,state,stage,book)
        assert state.rule in ("quiet","busy")
        self.signals=Signals(model,stage,state)
        if stage:
            self.op=Operator(model,stage,state,self.signals)
