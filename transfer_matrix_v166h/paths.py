"""Compute the minimum-norm step on two complementary subspaces."""
import torch
from allocation import Allocation
from rule import Rule
from matrix import dot,norm,sq,tr


def allocate(g,m,v,odds,limit):
    a = (g@v)@tr(v)
    d = g-a
    aa,dd = sq(a),sq(d)
    slope = dot(g,m)
    q = dot(a,m)/slope.clamp_max(-1e-20)
    ok = ((slope < -1e-20) & (q>0) & (q<1)
          & (aa>1e-6*(aa+dd)) & (dd>1e-6*(aa+dd)))
    q = torch.where(ok,q,0.)
    desired = odds*q/(1-q+odds*q)
    raw = ((desired-q)*slope)*(a/aa.clamp_min(1e-24)-d/dd.clamp_min(1e-24))
    ratio = norm(raw)/norm(m).clamp_min(1e-25)
    z = raw * (limit/ratio.clamp_min(limit))
    return z, a, ok, q, desired, ratio


class Intervention:
    def __init__(self,name,cfg,basis,means=None):
        self.name,self.cfg,self.basis = name,cfg,basis
        self.base = Rule("static",cfg) if name == "static" else Allocation("adaptive",cfg,basis)
        self.totals = [torch.zeros((*v.shape[:-2],1,7),device=v.device,dtype=torch.float64) for v in basis]

    def __call__(self,i,g,b,h,weights,memory):
        m, h, active = self.base(i,g,b,h,weights,memory)
        if self.name in ("static","adaptive"):
            return m,h,active
        z,a,ok,q,target,ratio = allocate(g,m,self.basis[i],self.cfg["odds"],self.cfg["cap"])
        if self.name == "length":
            new = m*(norm(m+z)/norm(m).clamp_min(1e-25))
        elif self.name == "opposite":
            new = m-z
        else:
            assert self.name in ("redirect","no_turn")
            new = m+z
        actual = torch.where(ok,dot(a,new)/dot(g,new).clamp_max(-1e-20),0.)
        rel = norm(new-m)/norm(m).clamp_min(1e-25)
        capped = ratio>self.cfg["cap"]
        error = torch.where(ok & ~capped,(actual-target).abs(),0.)
        self.totals[i].add_(torch.cat([ok.float(),q,target,actual,capped.float(),rel,error],-1).double())
        return new,h,active

    def update(self,i,delta,memory):
        pass

    def mean_t(self):
        return self.base.mean_t()

    def summary(self):
        if self.name in ("static","adaptive"):
            return []
        z = torch.cat([v.reshape(-1,7) for v in self.totals])/self.cfg["steps"][1]
        assert z.shape==(21,7) and torch.isfinite(z).all()
        if self.name in ("redirect","no_turn"):
            assert z[:,6].max()<1e-5 and (z[:,3]<=z[:,1]+1e-6).all()
        keys = ("active","before","target","after","capped","norm_ratio","uncapped_error")
        return [dict(index=i,**dict(zip(keys,vals))) for i,vals in enumerate(z.tolist())]
