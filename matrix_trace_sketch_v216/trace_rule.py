"""Rank-one plus diagonal right metric with a scalar response budget at each boundary."""
from pathlib import Path
import sys
from weakref import ref
import torch

root=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(root/"matrix_dual_transfer_v210"),str(root)]
from batcher import Grouped as Base,inner,tr
from matrix_signed_metric_v209.optimizer import observe,merge,mv,outer,dot,Factor,Metric


def trace(d,h,price):
    """tr(H inv(I+price H)) for nonnegative diagonal d plus h h'."""
    b=(1.+price*d).reciprocal()
    v=b*h
    return (b*d).sum(-1,keepdim=True)+dot(v,v)/(1.+price*dot(h,v))


def boundary(diag,h,tau):
    """All iterations operate on vectors at task entry. No per-step inverse."""
    e,h=diag.double(),h.double()
    d=(e-h.square()).clamp_min(0.)
    lo=torch.zeros_like(d[:,:1])
    hi=torch.full_like(lo,d.shape[-1]/tau)
    start=trace(d,h,lo)
    for _ in range(45):
        mid=.5*(lo+hi)
        more=trace(d,h,mid)>tau
        lo=torch.where(more,mid,lo)
        hi=torch.where(more,hi,mid)
    t=torch.where(start>tau,hi,0.)
    err=(trace(d,h,t)-start.clamp_max(tau)).abs().max()
    return t.to(diag),d.to(diag),float(err)


class Block:
    columns=("active","zero","base_work","base_outward","work","outward","cos","violation",
             "ratio","price","quad","angle","retained","line_mass","movement")

    @torch.no_grad()
    def __init__(self,w,mode,batches,prior=None):
        assert mode in ("total","line") and w.ndim==3
        self.mode=mode
        self.prior=prior
        self.metric=Metric(w.device,w.dtype)
        self.scale=.03
        self.current=torch.zeros_like(w[:,0,:])
        self.h=torch.zeros_like(self.current)
        self.worst=w.new_zeros(())
        self.actual=w.new_zeros(())
        self.rounding=w.new_zeros(())
        self.entry_size=0
        self.trace_error=0.
        if prior is not None:
            n=w.shape[-1]
            assert prior.shape==(len(w),2*n)
            a,l=prior.chunk(2,-1)
            price,d,self.trace_error=boundary(a,l,self.scale)
            self.price=price
            self.axis=l
            self.diag=d
            self.mass=dot(l,l)/a.sum(-1,keepdim=True).clamp_min(1.e-20)
            self.factor=Factor((price/n)*(d+l.square()),(price/n).sqrt()*l)
            self.entry=w.detach().clone() if mode=="total" else mv(w,l)
            self.entry_size=self.entry.nbytes

    def apply(self,x):
        y=outer(mv(x,self.axis),self.axis)
        return y+x*self.diag.unsqueeze(-2) if self.mode=="total" else y

    def residual(self,w):
        if self.mode=="total":
            return self.apply(w-self.entry)
        return outer(mv(w,self.axis)-self.entry,self.axis)

    def inward(self,x):
        return tr(self.factor.inward(tr(x)))

    def outward(self,u):
        return tr(self.factor.outward(tr(u)))

    @torch.no_grad()
    def export(self,calls):
        assert calls>0
        diag,h=self.current/calls,self.h/(calls**.5)
        if self.prior is not None:
            a,b=self.prior.chunk(2,-1)
            diag,h=diag+a,merge(b,h)
        return torch.cat([diag,h],-1)

    @torch.no_grad()
    def update(self,w,g,lr,base,rms):
        assert w.shape==g.shape and lr>0 and base>0 and rms>0
        _,diag,_,q=observe(g)
        self.current.add_(diag)
        self.h.copy_(merge(self.h,q))
        size=lr/base*rms*w[0].numel()**.5
        swap=w.shape[-2]>w.shape[-1]
        if self.prior is None:
            x=tr(g).contiguous() if swap else g
            d=-lr*(self.metric(x)@x)
            d=d*(size/inner(d,d).sqrt().clamp_min(1.e-20))
            return w+(tr(d) if swap else d),None
        risk=self.residual(w)
        p,r=self.inward(g),self.inward(risk)
        if swap:
            p,r=tr(p),tr(r)
        r=r/inner(r,r).sqrt().clamp_min(1.e-20)
        a=self.metric(p)
        y,v=a@p,a@r
        num=inner(r,y)
        alpha=(-num).clamp_min(0.)/inner(r,v).clamp_min(1.e-20)
        z=y+alpha*v
        ny,nz=inner(y,y).sqrt(),inner(z,z).sqrt()
        u=z/torch.maximum(ny,nz).clamp_min(1.e-20)
        d=-self.outward(tr(u) if swap else u)
        result=w+size*d
        actual=result-w
        move=2*inner(risk,actual)+inner(self.apply(actual),actual)
        price=self.price.unsqueeze(-1)
        quad=price*inner(self.apply(d),d)
        self.worst.copy_(torch.maximum(self.worst,(quad-1.).amax()))
        self.actual.copy_(torch.maximum(self.actual,(price*move/size**2-1.).amax()))
        err=inner(actual-size*d,actual-size*d).sqrt()
        rounding=err/(torch.finfo(w.dtype).eps*(inner(w,w).sqrt()+size).clamp_min(1.e-24))
        self.rounding.copy_(torch.maximum(self.rounding,rounding.amax()))
        init=y/ny.clamp_min(1.e-20)
        work=-inner(g,actual)/size
        cosine=inner(init,u)/inner(u,u).sqrt().clamp_min(1.e-20)
        stats=torch.cat([(alpha>0).to(w),(nz<=1.e-20).to(w),inner(p,init),-inner(r,init),work,
                         -inner(r,u),cosine,-inner(r,u),inner(d,d).sqrt(),price,quad,alpha,
                         inner(p,u)/inner(p,init).clamp_min(1.e-20),self.mass.unsqueeze(-1),move],-1)
        return result,stats.flatten(1)


class Grouped(Base):
    block=Block

    @torch.no_grad()
    def snapshot(self):
        book={}
        for ps,rule in zip(self.groups,self.rules,strict=True):
            values=rule.export(self.calls)
            for p,v in zip(ps,values.unbind(),strict=True):
                assert v.numel()==2*(p.numel()//p.shape[0])
                book[id(p)]=(ref(p),v)
        return book
