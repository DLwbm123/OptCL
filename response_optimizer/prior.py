"""Recover only the missing part of a proposal, relative to its fitted rows."""
import torch
from torch.nn import functional as F
from .step import factor,contrast
from .temporal import DualStep


def reconcile(x,z,prior,reference,mode):
    """All inputs describe the same new classes and unaugmented panel."""
    x,z = x.double(),z.double()
    w0 = prior.double()
    w0 = w0-w0.mean(0)
    mu,h,rho,g = factor(x)
    y = z-z.mean(0)
    missing = y-h@w0.T
    repair = torch.linalg.solve(g,h.T@missing).T
    w = w0+repair
    def objective(t):
        return (h@t.T-y).square().sum()+rho*(t-w0).square().sum()
    ref = reference.double()
    loss,base,plain = (objective(t) for t in (w,ref,w0))
    scale = max(1.e-20,float(y.square().sum()))
    assert float(loss-min(base,plain))<1.e-8*scale
    law = float((loss-base+((w-ref)@g*(w-ref)).sum()).abs())/scale
    assert law<1.e-8
    if mode=="matchednorm":
        w = w*ref.norm()/w.norm().clamp_min(1.e-20)
    if mode=="keeprows":
        w = w0
    b = z.mean(0)-mu@w.T
    log = dict(relative_gain=float((base-loss)/base.clamp_min(1.e-20)),
               before=float(plain)/scale,objective=float(loss)/scale,
               excess_error=law,ratio=float(w.norm()/ref.norm().clamp_min(1.e-20)))
    return w.float(),b.float(),log


class PriorStep(DualStep):
    @torch.no_grad()
    def replace(self,x,z):
        head = self.model.fc
        w,b,info = reconcile(x,z,self.previous,head.weight[-10:],self.mode)
        head.weight[-10:].copy_(w)
        head.bias[-10:].copy_(b)
        info["fit"] = float((F.linear(x,w,b)-z).norm()/z.norm().clamp_min(1.e-8))
        return info

    @torch.no_grad()
    def commit(self,candidate,logits,measure,points):
        self.previous = self.model.fc.weight[-10:].clone()
        # Retain the original ridge counterfactual for a same-input check.
        x,log = super().commit(candidate,logits,measure,points)
        log["ridge_fit"] = log.pop("fit")
        log.update(self.replace(x,contrast(logits[:,-10:])))
        if hasattr(self,"accepted_head"):
            self.accepted_head = [p[-10:].clone() for p in self.model.fc.parameters()]
        return x,log

    @torch.no_grad()
    def activate(self,s,slow,measure):
        x = super().activate(s,slow,measure)
        if s:
            self.replace(x,self.target)
        return x
