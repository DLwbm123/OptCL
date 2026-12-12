"""Robust deployment on the residual box. No changes to the committed path."""
import numpy as np
import torch
from .qp import gram, box_minimum
from .step import transfer
from .temporal import DualStep


def robust(k,h):
    """Solve a convex two-risk minimax by dual bisection, with a gap certificate."""
    k,h = (np.asarray(v,dtype=np.float64) for v in (k,h))
    n = len(k)
    one = np.ones(n)
    u,v = (np.sqrt(max(0.,x.sum())) for x in (k,h))
    ray = (u/(u+v)) if u+v else 0.
    best = ray*one
    scale = max(np.linalg.norm(k),np.linalg.norm(h),1.e-30)

    def risks(s):
        r = one-s
        return max(0.,float(r@k@r)),max(0.,float(s@h@s))

    upper = base = max(risks(best))
    lower = 0.
    left,right = 0.,1.
    for j in range(60):
        if upper-lower<=1.e-9*scale:
            break
        t = (left+right)/2
        g = (t*k+(1.-t)*h)/scale
        z = t*k/scale
        s,_ = box_minimum(z,g)
        a,b = risks(s)
        if max(a,b)<upper:
            upper,best = max(a,b),s
        # A supporting plane is valid even at a numerically inexact minimizer.
        d = 2*scale*(g@s-z.sum(1))
        floor = t*a+(1.-t)*b+np.minimum(d,0.).sum()-d@s
        lower = max(lower,float(floor))
        if a>b:
            left = t
        else:
            right = t
    gap = (upper-lower)/scale
    assert -1.e-8<=gap<1.e-7
    return best,dict(doses=best.tolist(),ray=ray,ray_risk=base,value=upper,
                     lower=lower,duality_gap=gap,state_risks=risks(best))


def risks(points,a,fc,ctl):
    rows = torch.stack([(1.-s)*(y-x) for s,x,y in zip(a,points,points[1:])])
    new = rows@fc[-10:].T
    new = (new-new.mean(-1,keepdim=True)).double()
    d = new-new.mean(1,keepdim=True)
    rhs = ctl.design.T@d.transpose(0,1).flatten(1)
    coef = torch.cholesky_solve(rhs,ctl.factor)
    residual = d-(ctl.design@coef).reshape(len(ctl.x),3,10).transpose(0,1)
    blocks = coef.reshape(len(coef),3,10).transpose(0,1)
    k = gram(residual,residual)+ctl.reg*gram(blocks,blocks)
    old = (rows@fc[:-10].T).reshape(3,len(ctl.x),-1,10)
    old = (old-old.mean(-1,keepdim=True)).double()
    h = gram(old,old)/old.size(2)
    return k.cpu().numpy(),h.cpu().numpy()


class FrontierStep(DualStep):
    def __init__(self,model,panel,loader,diagonal=False):
        super().__init__(model,panel,loader)
        self.diagonal = diagonal

    @torch.no_grad()
    def finish(self,candidate,logits,measure,points):
        slow,log = super().finish(candidate,logits,measure,points)
        if len(self.model.fc.weight)>10:
            k,h = risks(points,self.a,self.proposal_head,self)
            if self.diagonal:
                k,h = np.diag(np.diag(k)),np.diag(np.diag(h))
            self.doses,info = robust(k,h)
            log.update(info)
            # s remains the scalar comparator. deploy() uses the recorded vector.
            if not self.diagonal:
                assert abs(info["ray"]-log["s"])<1.e-5
        return slow,log

    @torch.no_grad()
    def activate(self,s,slow,measure):
        if not hasattr(self,"doses"):
            return super().activate(s,slow,measure)
        for q,(p,p0,j) in zip(self.q,self.anchor):
            p.copy_(q).lerp_(p0,float((1.-self.doses[j])*(1.-self.a[j])))
        x = measure()
        w,b = transfer(x,self.target)
        self.model.fc.weight[-10:].copy_(w)
        self.model.fc.bias[-10:].copy_(b)
        return x
