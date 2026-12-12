"""Historical class pairs define a pullback of discriminant score differences."""
import numpy as np
import torch
from torch.nn import functional as F
from response_optimizer.temporal import DualStep
from response_optimizer.step import contrast
from response_optimizer.qp import gram,box_minimum,allocate


def geometry(head):
    k=int(head.active)
    counts=head.counts[:k]
    d=len(head.gram)
    means=head.rhs[:,:k].T/counts[:,None]
    s=(head.gram-head.rhs[:,:k]@means)/counts.sum()
    s=(s+s.T)/2
    s.diagonal().add_((s.trace()/d).clamp_min(1.e-14))
    center=head.rhs.sum(1)/counts.sum()
    means=means-center
    v=torch.linalg.solve(s,means.T)
    q=means@v
    margin=(.5*(q.diagonal()[:,None]+q.diagonal()[None,:]-q-q.T)).clamp_min(0)
    b=-(center@v+.5*q.diagonal())
    return v,b,margin


def operator(v,margin,mode):
    k=margin.shape[0]
    mask=~torch.eye(k,dtype=torch.bool,device=v.device)
    groups=torch.arange(k,device=v.device)//10
    same=groups[:,None]==groups[None,:]
    weights=margin.clamp_min(1.e-12).pow(-2.)
    if mode=="uniform":
        weights=torch.ones_like(weights)
    if mode=="internal":
        weights=weights*same
    assert mode in ("pair","uniform","internal")
    weights=weights*mask
    lap=torch.diag(weights.sum(1))-weights
    a,b=torch.linalg.eigh(lap)
    u=v@(b*a.clamp_min(0.).sqrt())
    return u,weights


class PairStep(DualStep):
    @torch.no_grad()
    def __init__(self,model,panel,loader,base,mode):
        super().__init__(model,panel,loader)
        if model.fc.out_features==10:
            return
        v,_,margin=geometry(base)
        u,_=operator(v,margin,mode)
        x=self.x.double()
        unit=F.normalize(x,dim=1)
        w=model.fc.weight[:-10].double()
        z=contrast((x@w.T).reshape(len(x),-1,10))
        energy=z.square().sum()/z.shape[1]
        proxy=(unit@u).square().sum()
        self.scale=(energy/proxy).sqrt()
        self.map=u*self.scale
        self.trace_objective=True
        assert torch.isfinite(self.map).all() and energy>0
        assert torch.allclose((unit@self.map).square().sum(),energy,rtol=1.e-8)

    @torch.no_grad()
    def allocation(self,points):
        if not hasattr(self,"map"):
            return super().allocation(points)
        # Reuse the new-row objective, including its normalization.
        _,_,raw=allocate(points,self.model.fc.weight,self,"coupled")
        z=raw["geometry"]
        k=np.array(z["k"])
        g=np.array(z["target"])
        norm=[F.normalize(x.double(),dim=1) for x in points]
        rows=torch.stack([v-u for u,v in zip(norm,norm[1:])])@self.map
        h=gram(rows,rows).cpu().numpy()
        a,log=box_minimum(k,g+h)
        expected=points[0]+sum(float(c)*(v-u) for c,u,v in zip(a,points,points[1:]))
        log.update(scale=float(self.scale),full=float(h.sum()),accepted=float(a@h@a))
        if self.n==15:
            self.cost=float((1.-a)@h@(1.-a))
        return a,expected,log

    @torch.no_grad()
    def commit(self,candidate,logits,measure,points):
        slow,log=super().commit(candidate,logits,measure,points)
        if self.n==15 and hasattr(self,"map"):
            from math import sqrt
            log["native_B"]=log["B"]
            log["B"]=max(0.,self.cost)
            l,r=sqrt(log["A"]),sqrt(log["B"])
            log["s"]=l/(l+r) if l+r else 0.
        return slow,log
