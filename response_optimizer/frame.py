"""Separate infinitesimal coordinate changes from old-score deformation."""
from copy import deepcopy
import torch
from torch.nn import functional as F


@torch.no_grad()
def rotation(source,dest,labels,center):
    if torch.equal(source,dest):
        # No motion. Identity is optimal and the relative error is 0/0.
        return torch.eye(source.shape[1],device=source.device,dtype=torch.float64),0.
    x = F.normalize(source.double(),dim=1)
    y = F.normalize(dest.double(),dim=1)
    if center:
        group = F.one_hot(labels%10,10).double()
        for a in (x,y):
            a.sub_(group@((group.T@a)/group.sum(0)[:,None]))
    c = x.T@y
    c.diagonal().add_(x.square().sum()/x.shape[1])
    u,_,vh = torch.linalg.svd(c,full_matrices=False)
    q = u@vh
    assert (q.T@q-torch.eye(len(q),device=q.device)).abs().max()<1.e-8
    residual = float((x@q-y).norm()/(x-y).norm().clamp_min(1.e-12))
    assert residual<=1.+1.e-8
    return q,residual


@torch.no_grad()
def carry(head,source,dest,labels,center):
    q,residual = rotation(source,dest,labels,center)
    out = deepcopy(head)
    out.gram.copy_(q.T@head.gram@q)
    out.rhs.copy_(q.T@head.rhs)
    out.coef = out.intercept = None
    assert torch.allclose(out.gram.trace(),head.gram.trace(),rtol=1.e-9)
    assert torch.allclose(out.rhs.norm(),head.rhs.norm(),rtol=1.e-9)
    return out,residual

from .temporal import DualStep
from .qp import allocate


def remove_means(x,labels):
    if labels is None:
        return x
    h = F.one_hot(labels%10,10).double()
    return x-h@((h.T@x)/h.sum(0)[:,None])


class Rotation:
    """Frechet differential of the identity-regularized orthogonal Procrustes map."""
    def __init__(self,x,labels):
        self.labels = labels
        self.base = F.normalize(x.double(),dim=1)
        self.u = remove_means(self.base,labels)
        g = self.u.T@self.u
        self.reg = (g.trace()/len(g)).clamp_min(1.e-14)
        g.diagonal().add_(self.reg)
        lam,self.v = torch.linalg.eigh(g)
        self.den = lam[:,None]+lam[None,:]
        self.g = g

    def solve(self,delta):
        b = self.u.T@remove_means(delta,self.labels)
        skew = b-b.T
        omega = self.v@((self.v.T@skew@self.v)/self.den)@self.v.T
        return .5*(omega-omega.T),skew


class FrameStep(DualStep):
    @torch.no_grad()
    def __init__(self,model,panel,loader,labels):
        super().__init__(model,panel,loader)
        if model.fc.out_features>10:
            self.space = Rotation(self.x,labels)

    @torch.no_grad()
    def allocation(self,points):
        if not hasattr(self,"space"):
            return super().allocation(points)
        p = self.space
        corrected = []
        prev = p.base
        residuals = []
        for u,v in zip(points,points[1:]):
            next_x = F.normalize(v.double(),dim=1)
            omega,b = p.solve(next_x-prev)
            residuals.append((p.g@omega+omega@p.g-b).norm()/b.norm().clamp_min(1.e-12))
            corrected.append((v-u)-(points[0].double()@omega).float())
            prev = next_x
        prior = torch.stack(corrected)
        a,expected,log = allocate(points,self.model.fc.weight,self,"memory",prior)
        log.update(sylvester=float(torch.stack(residuals).max()),
                   remainder=float(prior.sum(0).norm()/(points[-1]-points[0]).norm().clamp_min(1.e-9)))
        if self.n==15:
            self.historic_rows = prior
        return a,expected,log
