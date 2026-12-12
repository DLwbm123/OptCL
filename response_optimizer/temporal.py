"""Separate an accepted long-term update from the proposal's transient residual."""
from copy import deepcopy
import math
import torch
from .step import contrast, transfer
from .stream import RecomputeStep


def balance(rows, a, weights, ctl, historic_rows=None):
    delta = sum((1.-c)*x for c,x in zip(a,rows))
    z = contrast(delta @ weights[-10:].T).double()
    y = z-z.mean(0)
    design = ctl.design
    w = torch.cholesky_solve(design.T@y,ctl.factor)
    first = float((y-design@w).square().sum()+ctl.reg*w.square().sum())
    prior = delta if historic_rows is None else sum((1.-c)*x for c,x in zip(a,historic_rows))
    zold = contrast((prior@weights[:-10].T).reshape(len(delta),-1,10)).double()
    second = float(zold.square().sum()/zold.size(1))
    l,r = math.sqrt(first),math.sqrt(second)
    s = l/(l+r) if l+r>0 else 0.
    return dict(A=first,B=second,s=s)


class DualStep(RecomputeStep):
    @torch.no_grad()
    def finish(self, candidate, logits, measure, points):
        # Preserve a proposal only for the last min-max allocation of each task.
        w = self.model.fc.weight
        if len(w)>10:
            self.q = [p.clone() for p,_,_ in self.anchor]
            self.target = contrast(logits[:,-10:])
        slow,log = super().commit(candidate,logits,measure,points)
        if len(w)>10:
            if getattr(self,"exposure",None) is not None:
                log.update(s=self.exposure)
            else:
                v = [y-x for x,y in zip(points,points[1:])]
                # Use pre-transfer classifier rows to price the proposal.
                log.update(balance(v,log["a"],self.proposal_head,self,getattr(self,"historic_rows",None)))
            self.accepted = [p.clone() for p,_,_ in self.anchor]
            self.accepted_head = [p[-10:].clone() for p in self.model.fc.parameters()]
            self.a = log["a"]
        else:
            log.update(A=0.,B=0.,s=0.)
        return slow,log

    @torch.no_grad()
    def commit(self,candidate,logits,measure,points):
        self.n = getattr(self,"n",0)+1
        if self.n<15:
            return super().commit(candidate,logits,measure,points)
        assert self.n==15
        self.proposal_head = self.model.fc.weight.clone()
        return self.finish(candidate,logits,measure,points)

    @torch.no_grad()
    def activate(self,s,slow,measure):
        if s:
            for q,(p,p0,j) in zip(self.q,self.anchor):
                p.copy_(q).lerp_(p0,(1.-s)*(1.-self.a[j]))
            x = measure()
            w,b = transfer(x,self.target)
            self.model.fc.weight[-10:].copy_(w)
            self.model.fc.bias[-10:].copy_(b)
        else:
            self.settle()
            x = slow
        return x

    @torch.no_grad()
    def deploy(self,s,history,labels,slow,measure):
        """A single deployed model. The history readout is never modified here."""
        x = self.activate(s,slow,measure)
        out = deepcopy(history)
        out.observe(x,labels,self.model.fc.out_features)
        return out

    @torch.no_grad()
    def settle(self):
        if hasattr(self,"accepted"):
            for t,(p,_,_) in zip(self.accepted,self.anchor):
                p.copy_(t)
            for t,p in zip(self.accepted_head,self.model.fc.parameters()):
                p[-10:].copy_(t)
