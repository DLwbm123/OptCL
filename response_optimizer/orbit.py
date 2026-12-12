"""Response targets in the invariant subspace of an observed view pair."""
import math
import torch
from .temporal import DualStep
from .qp import box_minimum,gram
from .step import contrast


def average(z):
    a,b = z.chunk(2,dim=0)
    mid = .5*(a+b)
    return torch.cat((mid,mid))


def residual(z,ctl):
    c = z-z.mean(0)
    design = ctl.design
    w = torch.cholesky_solve(design.T@c,ctl.factor)
    return c-design@w


def solve(rows,head,ctl):
    d = contrast(rows@head[-10:].T).double()
    predicted = d.sum(0)
    target = average(predicted)
    r = residual(target,ctl)
    q = (d*r).sum((1,2))
    g = gram(d,d)
    if len(head)>10:
        hist = contrast((rows@head[:-10].T).reshape(3,len(ctl.x),-1,10)).double()
        g += gram(hist,hist)/hist.size(2)
    a,log = box_minimum(torch.diag(q).cpu().numpy(),g.cpu().numpy())
    adjust = float((r*target).sum()-q.sum())
    log["loss"] += adjust
    log["base"] += adjust
    log["discord"] = float((target-predicted).square().sum()/predicted.square().sum().clamp_min(1.e-12))
    if len(head)>10 and ctl.n==15:
        accepted = torch.einsum("i,ijk->jk",torch.as_tensor(a,device=q.device),d)
        v = predicted-accepted
        rv = residual(v,ctl)
        slope = float((rv*(target-accepted)).sum())
        A = max(0.,float((rv*v).sum()))
        p = min(1.,max(0.,slope/A)) if A>1.e-12 else 0.
        O = sum((1.-c)*h for c,h in zip(a,hist))
        B = float(O.square().sum()/O.size(1))
        amount = p*math.sqrt(A)/(math.sqrt(A)+math.sqrt(B)) if A+B>0 else 0.
        log.update(optimal_on_ray=p,curve=A,slope=slope,risk=B,exposure=amount)
    return a,log


class OrbitStep(DualStep):
    def __init__(self,model,panel,loader,rule):
        super().__init__(model,panel,loader)
        self.rule = rule

    @torch.no_grad()
    def allocation(self,points):
        if self.rule!="coherent":
            return super().allocation(points)
        rows = torch.stack([b-a for a,b in zip(points,points[1:])])
        a,log = solve(rows,self.model.fc.weight,self)
        predicted = points[0]+sum(float(c)*v for c,v in zip(a,rows))
        return a,predicted,log

    @torch.no_grad()
    def commit(self,candidate,logits,measure,points):
        scores = average(logits) if self.rule!="paired" else logits
        x,log = super().commit(candidate,scores,measure,points)
        if "exposure" in log:
            log["uncorrected_s"] = log["s"]
            log["s"] = log["exposure"]
        return x,log


class Mirror:
    """Generate a second unaugmented panel, mirrored in the image-width axis."""
    def __init__(self,data):
        self.data = data

    def batches(self,ids):
        for x,y in self.data.batches(ids):
            yield x.flip((-1,)),y
