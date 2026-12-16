"""One non-expansion step in matrix coordinates. Inputs are batches of m-by-n matrices."""
import torch


def tr(x):
    return x.transpose(-1,-2)


def prod(x,y):
    return (x*y).sum((-1,-2),keepdim=True)


def energy(x):
    return prod(x,x)


def reject(x,c):
    return x-(x@c)@tr(c)


def overflow(origin,move):
    y=origin+move
    length=energy(y).sqrt()
    den=length*(length+energy(origin).sqrt())
    excess=(2*prod(origin,move)+energy(move)).relu()
    return y*(excess/den.clamp_min(1e-35)).clamp_max(1)


def pieces(x,l,v):
    b=x.unsqueeze(0)@v
    a=tr(l)@x.unsqueeze(0)-(tr(l)@b)@tr(v)
    return a,b


def parts(x,l,f,v,d):
    a,b=pieces(x,l,v)
    h=f-(tr(l)@d)@tr(v)
    return h,a,b


def residual(x,l,f,v,d):
    h,a,b=parts(x,l,f,v,d)
    u,t=overflow(h,a),overflow(d,b)
    value=(energy(t)+energy(u)).mean(0)
    return value,u,t


def tangential(t,g,c):
    y,h=reject(t,c),reject(g,c)
    den=energy(h)
    z=y-h*(prod(h,y)/den.clamp_min(1e-25))
    return torch.where(energy(g)==0,y,torch.where((den>1e-12*energy(g)) & (den>1e-25),z,0.))


def solve(x,g,c,l,f,v,d,rule):
    before,u,t=residual(x,l,f,v,d)
    field=(t@tr(v)+l@reject(u,v)).mean(0)
    z=-tangential(field,g,c)
    proposal=x+z
    after,_,_=residual(proposal,l,f,v,d)
    xx=energy(x)
    length=xx.clamp_min(1e-22).sqrt()
    if rule=="length":
        actual=x*(energy(proposal).sqrt()/length)
    else:
        assert rule=="inside"
        actual=proposal
    applied=after if rule=="inside" else residual(actual,l,f,v,d)[0]
    n=energy(z)
    diagnostics=[xx,n,before,after,applied,energy(actual),-prod(g,x),-prod(g,actual),
                 (n>1e-8*xx).float(),(n+after-before).relu()/xx.clamp_min(1e-22),
                 prod(z,g).abs()/(length*energy(g).sqrt()).clamp_min(1e-22),
                 energy(z@c).sqrt()/length,
                 (energy(proposal).sqrt()-energy(actual).sqrt()).abs()/length]
    return actual,torch.cat(diagnostics,-1)
