"""Solve for a prescribed amount of progress on a coherent source contrast."""
from pathlib import Path
import sys
import torch

root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"matrix_source_shift_v197"))
from shift import Matrix as Shift,Operator as Work,Signals,Base,loop,original
from geometry import inner,tr


def normalized(x):
    return x/x.norm(dim=-1,keepdim=True).clamp_min(1.e-20)


def direction(w,a,b,history):
    v=(w@(a-b).unsqueeze(-1)).squeeze(-1)
    v=normalized(v-v.mean(-1,keepdim=True))
    u=normalized(a+b)
    last_v,last_u=history
    h=((v*last_v).sum(-1)*(u*last_u).sum(-1)).clamp(0.,1.)
    last_v.copy_(v)
    last_u.copy_(u)
    return v.unsqueeze(-1)*u.unsqueeze(-2),h[:,None,None]


def unit(x):
    return x/inner(x,x).sqrt().clamp_min(1.e-20)


def solve(g,r,h,scale,metric):
    # r is already Frobenius-normalized, or zero if the contrast is undefined.
    swap=g.size(-2)>g.size(-1)
    x,q=(tr(g),tr(r)) if swap else (g,r)
    a=metric(x)
    y,v=a@x,a@q
    ng=inner(x,y).clamp_min(0).sqrt()
    nr=inner(q,v).clamp_min(0).sqrt()
    U=y/ng.clamp_min(1.e-20)
    V=v/nr.clamp_min(1.e-20)
    c=(inner(U,q)/nr.clamp_min(1.e-20)).clamp(-1.,1.)
    valid=(nr>1.e-15)&(ng>1.e-15)
    t=torch.where(valid,torch.minimum(h*scale,((1.+c)*.5).sqrt()),0.)
    active=valid&(c<t)
    # The active solution is a positive rescaling of (U-c V)+beta V.
    beta=t*((1.-c.square())/(1.-t.square()).clamp_min(1.e-12)).sqrt()
    z=U+torch.where(active,beta-c,0.)*V
    zero=(ng<=1.e-15)|(valid&(c<=-1.+1.e-6))
    z=torch.where(zero,0.,z)
    pre,u=unit(y),unit(z)
    # Audit metric cosines directly from the returned ray, before fixed RMS scaling.
    length=torch.where(active,((1.-c.square())/(1.-t.square()).clamp_min(1.e-12)).sqrt(),1.)
    achieved=torch.where(valid&~zero,inner(z,q)/(nr*length).clamp_min(1.e-20),0.)
    main=torch.where(~zero,inner(z,x)/(ng*length).clamp_min(1.e-20),0.)
    residual=torch.where(zero,0.,t-achieved)
    stats=torch.cat((active.to(x),zero.to(x),inner(pre,x),-inner(pre,q),
                     inner(u,x),-inner(u,q),inner(pre,u),residual,h,t,c,achieved,main),-1).flatten(1)
    return (tr(u) if swap else u),stats


class Operator(Work):
    def __init__(self,model,stage,state,signals):
        super().__init__(model,stage,state.plan,signals)
        horizon=state.batches*(state.plan["epochs"] if state.rule=="task" else 1)
        self.scale=horizon**(-.5)
        self.history=[(ps[0].new_zeros(len(ps),ps[0].size(0)),ps[0].new_zeros(len(ps),ps[0][0].numel()))
                      for ps in self.groups]
        self.extra=[v.new_zeros(len(v),5) for v in self.audit]

    def kernel(self):
        values,probes=[],[]
        for ps,audit,hist,extra in zip(self.groups,self.audit,self.history,self.extra,strict=True):
            w=torch.stack([p.reshape(p.size(0),-1) for p in ps])
            g=torch.stack([p.grad.reshape(p.size(0),-1) for p in ps])
            a=torch.stack([self.capture.current[p] for p in ps])
            b=torch.stack([self.capture.other[p] for p in ps])
            r,h=direction(w,a,b,hist)
            u,stats=solve(g,r,h,self.scale,self.metric)
            probes.append(stats)
            audit.add_(stats[:,:7].double())
            extra.add_(stats[:,8:].double())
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
        data["scale"]=self.scale
        data["previous_bytes"]=sum(a.nbytes+b.nbytes for a,b in self.history)
        cols=("coherence","target","before","after","main")
        extra={p:dict(zip(cols,row,strict=True)) for ps,z in zip(self.groups,self.extra,strict=True)
               for p,row in zip(ps,(z/self.calls).tolist(),strict=True)}
        for p,d in zip((p for p in self.model.parameters() if p.ndim>1),data["parts"],strict=True):
            d.update(extra[p])
        return data


class Matrix(Shift):
    def __init__(self,model,task,state,stage,book):
        Base.__init__(self,model,task,state,stage,book)
        assert state.rule in ("task","epoch")
        self.signals=Signals(model,stage,state)
        if stage:
            self.op=Operator(model,stage,state,self.signals)
