"""Tests of the local claims and failure cases in response_zh.md."""
import math
import torch
from response import contract,blocks,join,sq,inner


def test():
    torch.manual_seed(610462)
    args={"dtype":torch.float64}
    max_err=0.
    cases=0
    for k in [1,2,9]:
        for repeated in (False,True):
            m,n,r=5,17,3
            for scale in [0.,.01,1.,10.]:
                batch=6
                draw=lambda *shape: torch.randn(batch,*shape,**args)
                vs=torch.linalg.qr(draw(k,n,r)).Q
                if repeated:
                    vs=vs[:,:1].expand_as(vs)
                v=join(vs)/math.sqrt(k)
                x=draw(m,n)
                g=-x+draw(m,n)*.05
                d=join(draw(k,m,r))*scale/math.sqrt(k)
                for beta in [0.,.25,.9,1.]:
                    z,info=contract(g,x,v,d,r,beta)
                    def val(w):
                        d0=blocks(d,r)
                        a=blocks(d+w@v,r)
                        return (sq(a).sqrt()-sq(d0).sqrt()).clamp_min(0).square().sum(-3)
                    q=val(x)
                    errs=[(q-info[...,5:6]).abs().max(),torch.relu(val(z)-q).max(),
                          torch.relu(sq(z)-sq(x)).max(),torch.relu(inner(g,z)-beta*inner(g,x)).max(),
                          info[...,8:].abs().max()]
                    if k==1 and beta==0:
                        # The analytical preimage projection, when descent permits it.
                        end=d+x@v
                        step=(end*(1.-sq(d).sqrt()/sq(end).sqrt()).clamp_min(0))@v.transpose(-1,-2)
                        exact=x-step
                        good=(inner(g,exact)<=0)
                        errs.append(((exact-z)*good).abs().max())
                    # An arbitrary displacement in the complement is feasible.
                    qv=torch.linalg.qr(v,mode="reduced").Q
                    w=draw(m,n)
                    w=w-(w@qv)@qv.transpose(-1,-2)
                    errs.append(torch.relu(sq(z-w)-sq(x-w)).max())
                    max_err=max(max_err,max(float(u) for u in errs))
                    cases+=batch
    v=torch.tensor([[1.],[0.]],**args)
    d=torch.tensor([[1.]],**args)
    for value,target in [(-1.5,-1.5),(-3.,-2.),(0.,0.),(.5,0.)]:
        x=torch.tensor([[value,1.]],**args)
        z,_=contract(-x,x,v,d,1,0.)
        assert torch.allclose(z,torch.tensor([[target,1.]],**args))
    assert max_err<1e-10,max_err
    # A large old response and a tiny aligned step give equal FP32 radii under
    # direct subtraction. The signed increment still resolves their difference.
    from response import excess
    a=torch.ones(1,1,dtype=torch.float32)
    dx=torch.full_like(a,1e-8)
    assert (a+dx).item()==1. and abs(excess(a,dx,a).item()-1e-8)<1e-14
    assert excess(a,-dx,a).item()==0.
    return dict(response_checks=cases,scalar_cases=4,max_bound_error=max_err,small_step=True)
