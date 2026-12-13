"""Minimize a linear proxy on a box of plane angles with one linear constraint."""
import torch


def choose(a,b,tie,budget=0.):
    # Both slopes are derivatives at zero in exactly the same plane order.
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    def sign(x):
        return torch.where(x==0,tie,-x.sign())
    raw=sign(a)
    if b@raw<=-budget:
        return raw,0.
    # As lambda increases, b @ sign(a+lambda*b) is nonincreasing
    # for the negative-sign convention above. Return the feasible side.
    lo,hi=0.,float((a[b!=0].abs()/b[b!=0].abs()).max())*2+1.
    # Start near the norm ratio, then bracket to avoid a large dynamic range.
    hi=min(hi,float(a.norm()/b.norm())+1.e-30)
    for _ in range(256):
        if b@sign(a+hi*b)<=-budget:
            break
        lo,hi=hi,hi*2
    else:
        raise ArithmeticError("bracket")
    for _ in range(40):
        mid=(lo+hi)*.5
        if b@sign(a+mid*b)>-budget:
            lo=mid
        else:
            hi=mid
    selected=sign(a+hi*b)
    assert b@selected<=-budget
    return selected,hi


def slopes(mats,pairs,grads):
    parts=[]
    for (_,_,d),axes,g in zip(mats,pairs,grads):
        for (u,v,_),x,y in zip(axes,(d,d.T),(g,g.T)):
            parts.append((y[v]*x[u]-y[u]*x[v]).sum(1))
    return torch.cat(parts)


def signals(a,b,u,r):
    r=r.to(a)
    out={}
    for name,score in (("safe",a),("plain",a),("random",r),("uniform",u)):
        s,dual=(torch.where(a==0,r,-a.sign()),0.) if name=="plain" else choose(score,b,r)
        assert (s.abs()==1).all()
        out[name]=dict(s=s.to("cpu",torch.int8),dual=dual,proxy=float(a@s),new=float(b@s))
    return out
