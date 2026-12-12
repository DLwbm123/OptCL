"""Solve a class-comparison problem using only pooled training moments."""
import torch
from torch.nn import functional as F


def distances(gram):
    diag=gram.diagonal()
    return (diag[:,None]+diag[None,:]-gram-gram.T).clamp_min(0.)


def system(weights,hot):
    lap=torch.diag(weights.sum(1))-weights
    l=hot.T@lap@hot
    # Gauge sum over tasks = 0. Add a projector on the common direction.
    pt=l+torch.ones_like(l)*l.trace()/len(l)
    lift=torch.linalg.solve(pt,hot.T@lap)
    return lift,pt


def intercept(means,w,b,weights,hot,pt):
    e=means@w.T
    # Center the two opposed margins about their pair-specific midpoint.
    left=e.diagonal()[:,None]-e
    defect=.5*(left-left.T)+b[:,None]-b[None,:]
    r=hot.T@(weights*defect).sum(1)
    t=torch.linalg.solve(pt,-r)
    return t


def build(base):
    k=int(base.active)
    d=len(base.gram)
    groups=torch.arange(k,device=base.gram.device)//10
    hot=F.one_hot(groups,k//10).double()
    c=base.counts[:k]
    assert k%10==0 and (c>0).all()
    mu=base.rhs[:,:k].T/c[:,None]
    ref=base.coef.T
    b=base.intercept
    if k==10:
        # No cross-group decision yet.
        return {r:(ref,b) for r in NAMES},{}
    center=(mu*c[:,None]).sum(0)/c.sum()
    mu=mu-center
    b0=b+ref@center
    same=groups[:,None]==groups[None,:]
    cov=(base.gram-base.rhs[:,:k]@(mu+center))/c.sum()
    cov=.5*(cov+cov.T)
    cov.diagonal().add_((cov.trace()/d).clamp_min(1.e-14))
    # Fisher targets only set a scale from within-task contrasts.
    target=torch.linalg.solve(cov,mu.T).T
    v=mu@ref.T
    gain=distances(v)
    cross=v.diagonal()[:,None]+v.diagonal()[None,:]-v-v.T
    variance=distances(ref@cov@ref.T)
    q=distances(mu@target.T)
    scale=cross[same].sum()/q[same].sum()
    assert scale>0.
    ideal=target*scale
    omega=(1.+gain.square()/(2.*variance).clamp_min(1.e-18)).reciprocal()
    omega.masked_fill_(same,0.)
    weights=omega/omega.sum()
    weights=(weights+weights.T)/2
    residual=ideal-ref
    def cost(w):
        e=w-ideal
        return (distances(e@cov@e.T)*weights).sum()
    out={}
    def put(name,w,bias):
        out[name]=(w,bias-w@center)
    put("original",ref,b0)
    stats=dict(scale=float(scale),before=float(cost(ref)))
    for r,g in (("graph",weights),("uniform",(~same).double())):
        op,pt=system(g,hot)
        adjust=op@residual
        w=ref+hot@adjust
        t=intercept(mu,w,b0,g,hot,pt)
        put(r,w,b0+hot@t)
        stats[r]=float(cost(w))
        if r=="graph":
            put("bias",ref,b0+hot@intercept(mu,ref,b0,g,hot,pt))
            put("direction",w,b0)
            e=mu@w.T
            v=e.diagonal()[:,None]-e
            h=b0+hot@t
            slack=.5*(v-v.T)+h[:,None]-h[None,:]
            bias_err=(hot.T@(g*slack).sum(1)).abs().max()
            err=(op@(ideal-w)).abs().max()
            stats.update(rhs=float(err),bias_err=float(bias_err),
                         stationary=float(adjust.sum(0).abs().max()))
    put("linear",ideal,-.5*(mu*ideal).sum(1))
    assert stats["graph"]<=min(stats["before"],stats["uniform"])+1.e-8
    assert max(stats[k] for k in ("rhs","bias_err","stationary"))<1.e-7
    return out,stats


NAMES=("original","graph","bias","direction","uniform","linear")


def predict(x,base,params):
    f=base.features(x)
    z={k:f@w.T+b for k,(w,b) in params.items()}
    original=base(x)
    assert torch.allclose(z["original"],original,atol=1.e-10)
    z["original"]=original
    within=original.reshape(len(x),-1,10)
    for k in ("graph","bias","direction","uniform"):
        delta=z[k].reshape(len(x),-1,10)-within
        assert (delta-delta[:,:,:1]).abs().max()<1.e-9
        assert torch.equal(z[k].reshape_as(within).argmax(2),within.argmax(2))
    return z
