"""Equalize relative response loss across every previous group."""
from itertools import product
import numpy as np
import torch
from scipy.optimize import linprog,minimize
from response_optimizer.temporal import DualStep
from response_optimizer.qp import box_minimum,gram


def risk_functions(g,q,loss,old,refs):
    mat = np.concatenate([g[None]/loss,old/refs[:,None,None]])
    vec = np.zeros((len(mat),3))
    vec[0] = -2*q/loss
    base = np.zeros(len(mat))
    base[0]=1.

    def evaluate(x):
        gx = mat@x
        return (gx+vec)@x+base,2*gx+vec
    return evaluate


def solve(evaluate,ray):
    """Bound the minimax solution above and below, independently of SLSQP exit flags."""
    best = ray.copy()
    upper = max(evaluate(best)[0])
    lower = 0.
    for step in range(4):
        def cons(x):
            return x[-1]-evaluate(x[:3])[0]
        def jac(x):
            gradients = evaluate(x[:3])[1]
            return np.c_[-gradients,np.ones(len(gradients))]
        result = minimize(lambda x:x[3],np.r_[best,upper],method="SLSQP",
                          jac=lambda x:np.array([0.,0.,0.,1.]),bounds=[(0,1)]*3+[(0,None)],
                          constraints=dict(type="ineq",fun=cons,jac=jac),
                          options=dict(ftol=1.e-12 if not step else 1.e-14,maxiter=250))
        x = result.x[:3].clip(0.,1.)
        val,grad = evaluate(x)
        if max(val)<upper:
            best,upper=x.copy(),float(max(val))
        # Minimize the maximum of the supporting planes over the coefficient box.
        # Any simplex weights on those planes give an independent dual lower bound.
        lp = linprog([0.,0.,0.,1.],A_ub=np.c_[grad,-np.ones(len(val))],
                     b_ub=grad@x-val,bounds=[(0.,1.)]*3+[(None,None)],method="highs")
        assert lp.success
        weights = np.maximum(0.,-lp.ineqlin.marginals)
        weights /= weights.sum()
        slope = weights@grad
        bound = float(weights@val-slope@x+np.minimum(0.,slope).sum())
        lower = max(lower,bound)
        if upper-lower<1.e-7:
            break
    assert -1.e-7<=upper-lower<1.e-6,(upper,lower)
    return best,dict(value=upper,lower=lower,gap=upper-lower)


def canonical(g,b):
    """Smallest Euclidean coefficient vector giving the same ideal response."""
    values,u=np.linalg.eigh(g)
    rows=u[:,values>max(1.e-30,values[-1])*1.e-12].T
    if len(rows)==len(b):
        return b
    best=b
    for face in product((-1.,0.,1.),repeat=len(b)):
        p=np.array(face)
        free=p<0.
        p[free]=0.
        if free.any():
            p[free]=np.linalg.lstsq(rows[:,free],rows@(b-p),rcond=1.e-12)[0]
        if min(p)<-1.e-10 or max(p)>1.+1.e-10:
            continue
        p=p.clip(0.,1.)
        if np.linalg.norm(rows@(p-b))<1.e-10 and p@p<best@best:
            best=p
    assert np.linalg.norm(g@(best-b))<1.e-8*max(np.linalg.norm(g),1.e-30)
    return best


def allocate(k,g,old,mode):
    b=canonical(g,box_minimum(k,g)[0])
    q = k.sum(1)
    loss = float(b@(2*q-g@b))
    refs = (old@b)@b
    if loss<=1.e-12*max(1.e-30,np.linalg.norm(k)):
        return np.zeros(3),dict(weak=True,a=[0.]*3)
    curvature = float(b@g@b/loss)
    assert -1.e-8<=curvature<=1.+1.e-8
    fraction = 2./(1.+curvature+np.sqrt((1.+curvature)**2+4*(1.-curvature)))
    ray = b*fraction
    if any(refs<=1.e-12*np.linalg.norm(old,axis=(1,2))):
        return ray,dict(weak=True,a=ray.tolist())
    risk = risk_functions(g,q,loss,old,refs)
    assert max(risk(ray)[0])<=(3.-np.sqrt(5.))/2+1.e-7
    if mode=="strata":
        a,log = solve(risk,ray)
    elif mode=="pooled":
        total = risk_functions(g,q,loss,old.sum(0,keepdims=True),np.array([refs.sum()]))
        a,log = solve(total,ray)
    else:
        assert mode=="line"
        a,log = ray,dict(value=fraction**2,lower=fraction**2,gap=0.)
    previous,_ = box_minimum(k,g+old.mean(0))
    old_value = float(max(risk(previous)[0]))
    ratios = risk(a)[0]
    log.update(weak=False,a=a.tolist(),ideal=b.tolist(),fraction=fraction,prior=old_value,
               ratios=ratios.tolist(),worst=float(max(ratios)),regret=float(ratios[0]))
    if mode=="strata":
        assert log["worst"]<=min(fraction**2,old_value)+1.e-6
    return a,log


class StrataStep(DualStep):
    @torch.no_grad()
    def allocation(self,points):
        fc=self.model.fc.weight
        if len(fc)==10:
            return super().allocation(points)
        rows=torch.stack([y-x for x,y in zip(points,points[1:])])
        current=rows@fc[-10:].T
        z=(current-current.mean(-1,keepdim=True)).double()
        d=z-z.mean(1,keepdim=True)
        design=self.design
        coeff=torch.cholesky_solve(design.T@d.transpose(0,1).flatten(1),self.factor)
        r=d-(design@coeff).reshape(len(self.x),3,10).transpose(0,1)
        k=gram(z,r)
        old=(rows@fc[:-10].T).reshape(3,len(self.x),-1,10)
        old=(old-old.mean(-1,keepdim=True)).double().permute(2,0,1,3).flatten(2)
        h=old@old.transpose(1,2)
        a,log=allocate(((k+k.T)/2).cpu().numpy(),gram(z,z).cpu().numpy(),h.cpu().numpy(),self.mode)
        expected=points[0]+sum(float(s)*v for s,v in zip(a,rows))
        return a,expected,log
