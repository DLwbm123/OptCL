"""Bound source progress by input separation and condition it on the current response."""
from pathlib import Path
import sys
import torch

root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"matrix_progress_via_shift_v198"))
from progress import Operator as Prior,Shift,Base,Signals,direction,normalized,unit,inner,tr,loop,original


def inputs(w,a,b,history):
    r,h=direction(w,a,b,history)
    v,_=history
    n=v.unsqueeze(-1)*normalized(a).unsqueeze(-2)
    x,y=normalized(a),normalized(b)
    # Magnitude of the component of the replay input orthogonal to the current one.
    e=(y-(x*y).sum(-1,keepdim=True)*x).norm(dim=-1).clamp_max(1.)
    e=torch.where(a.norm(dim=-1)>1.e-15,e,0.)
    return r,n,h,e[:,None,None]


def positive_sqrt(x):
    return x.clamp_min(0.).sqrt()


def solve(g,r,n,h,e,scale,metric,shield):
    swap=g.size(-2)>g.size(-1)
    x,q,k=(tr(g),tr(r),tr(n)) if swap else (g,r,n)
    A=metric(x)
    y,v,f=A@x,A@q,A@k
    ng,nr,nn=[positive_sqrt(inner(i,j)) for i,j in ((x,y),(q,v),(k,f))]
    U=y/ng.clamp_min(1.e-20)
    V=v/nr.clamp_min(1.e-20)
    N=f/nn.clamp_min(1.e-20)
    risk=lambda a:inner(a,q)/nr.clamp_min(1.e-20)
    harm=lambda a:inner(a,k)/nn.clamp_min(1.e-20)
    c=risk(U).clamp(-1.,1.)
    valid=(nr>1.e-15)&(ng>1.e-15)
    zero=(ng<=1.e-15)|(valid&(c<=-1.+1.e-6))
    t=torch.where(valid,torch.minimum(h*scale*e,positive_sqrt((1.+c)*.5)),0.)
    active=valid&(c<t)
    # Z is the best direction with no negative midpoint progress.
    def best(s):
        ratio=positive_sqrt((1.-s.square())/(1.-c.square()).clamp_min(1.e-8))
        return torch.where(valid&(c<s),ratio*(U-c*V)+s*V,U)
    Z=best(torch.zeros_like(t))
    z=best(t)
    old=harm(Z)
    excess=harm(z)-old
    bind=active&(t>0.)&(excess>0.)&(nn>1.e-15)&~zero
    request=t
    if shield:
        # On the plane <N,Y>_inv=old, the remaining dual is the component
        # of V orthogonal to N. Limit extra motion along that component.
        gamma=risk(N).clamp(-1.,1.)
        s=positive_sqrt(1.-gamma.square())
        P=(V-gamma*N)/s.clamp_min(1.e-6)
        B2=(1.-old.square()).clamp_min(0.)
        d=(c.clamp_min(0.)-gamma*old)/s.clamp_min(1.e-6)
        upper=positive_sqrt(B2)
        j=torch.minimum((t-gamma*old)/s.clamp_min(1.e-6),torch.minimum(upper,d+h*scale))
        l2=B2-d.square()
        a=positive_sqrt((B2-j.square())/l2.clamp_min(1.e-7))
        trial=old*N+j*P+a*(Z-old*N-d*P)
        ok=(s>1.e-3)&(l2>1.e-5)&(j>d)&(inner(x,trial)>0.)
        z=torch.where(bind,torch.where(ok,trial,Z),z)
        t=torch.where(bind,torch.where(ok,gamma*old+s*j,c.clamp_min(0.)),t)
    z=torch.where(zero,0.,z)
    u,pre,past=unit(z),unit(y),unit(Z)
    achieved=torch.where(valid,risk(z),0.)
    main=inner(z,x)/ng.clamp_min(1.e-20)
    leak=torch.where(zero,0.,harm(z)-old)
    residual=torch.where(zero,0.,t-achieved)
    if shield:
        residual=torch.maximum(residual,leak)
    stats=torch.cat((active.to(x),zero.to(x),inner(pre,x),-inner(pre,q),inner(u,x),-inner(u,q),
                     inner(pre,u),residual,h,t,c,achieved,main,e,request,bind.to(x),leak,
                     inner(k,u-past),inner(k,u-past).clamp_min(0.),(request-t).clamp_min(0.)),-1)
    return (tr(u) if swap else u),stats.flatten(1)


class Operator(Prior):
    def __init__(self,model,stage,state,signals):
        super().__init__(model,stage,state,signals)
        self.shield=state.rule=="shield"
        self.details=[v.new_zeros(len(v),7) for v in self.audit]

    def kernel(self):
        values,probes=[],[]
        for ps,audit,hist,extra,dt in zip(self.groups,self.audit,self.history,self.extra,self.details,strict=True):
            w=torch.stack([p.reshape(p.size(0),-1) for p in ps])
            g=torch.stack([p.grad.reshape(p.size(0),-1) for p in ps])
            a=torch.stack([self.capture.current[p] for p in ps])
            b=torch.stack([self.capture.other[p] for p in ps])
            r,n,h,e=inputs(w,a,b,hist)
            u,stats=solve(g,r,n,h,e,self.scale,self.metric,self.shield)
            probes.append(stats)
            audit.add_(stats[:,:7].double())
            extra.add_(stats[:,8:13].double())
            dt.add_(stats[:,13:].double())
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
        cols=("separation","requested","binding","excess","actual","positive","relaxed")
        extra={p:dict(zip(cols,row,strict=True)) for ps,z in zip(self.groups,self.details,strict=True)
               for p,row in zip(ps,(z/self.calls).tolist(),strict=True)}
        for p,d in zip((p for p in self.model.parameters() if p.ndim>1),data["parts"],strict=True):
            d.update(extra[p])
        return data


class Matrix(Shift):
    def __init__(self,model,task,state,stage,book):
        Base.__init__(self,model,task,state,stage,book)
        assert state.rule in ("angle","shield")
        self.signals=Signals(model,stage,state)
        if stage:
            self.op=Operator(model,stage,state,self.signals)
