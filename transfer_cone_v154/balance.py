"""Two normalized descent fractions under independent discrete plane restrictions."""
from pathlib import Path
import sys
import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"transfer_pressure_v150"))
from budget import Budget


def optimize(old, new, allowed):
    """Return equal-weight controls and a certified near-maximin discrete choice."""
    assert old.shape==new.shape==allowed.shape
    assert (old[:,0]==0).all() and (new[:,0]==0).all() and allowed[:,0].all()
    assert np.isfinite(old).all() and np.isfinite(new).all()
    def choose(scores):
        return np.where(allowed,scores,-np.inf).argmax(axis=1)
    def peak(s):
        return float(np.where(allowed,s,-np.inf).max(axis=1).sum())
    p,q=peak(old),peak(new)
    if min(p,q)==0.:
        # No action can improve both. The two normalized rules abstain.
        zero = np.zeros(len(old),dtype=np.int64)
        return dict(fixed=choose(old+new),normalized=zero,current=choose(new),maximin=zero),dict(
            capacity_old=p,capacity_new=q,lower=0.,upper=0.,gap=0.,weight=None)
    u,v=old/p,new/q
    row = np.arange(len(u))
    x = np.zeros(len(u),dtype=np.int64)
    lower,upper,at = 0.,float("inf"),0.
    def evaluate(lam):
        nonlocal lower,upper,x,at
        k = choose(lam*u+(1.-lam)*v)
        a,b = float(u[row,k].sum()),float(v[row,k].sum())
        bound = lam*a+(1.-lam)*b
        if bound<upper:
            upper,at = bound,lam
        if min(a,b)>lower:
            x,lower = k,min(a,b)
        return a-b
    left,right = evaluate(0.),evaluate(1.)
    lo,hi = 0.,1.
    if left<0 and right>0:
        for _ in range(52):
            mid = (lo+hi)*.5
            if evaluate(mid)<0:
                lo=mid
            else:
                hi=mid
    assert lower<=upper+1.e-12 and allowed[row,x].all()
    assert abs(min(float(u[row,x].sum()),float(v[row,x].sum()))-lower)<1.e-12
    return dict(fixed=choose(old+new),normalized=choose(u+v),current=choose(v),maximin=x),dict(
        capacity_old=p,capacity_new=q,lower=lower,upper=upper,gap=max(0.,upper-lower),weight=at)


def choices(params,delta,guard,old,new,angle,right):
    budget = Budget(params,delta,angle,right,old,guard,new)
    indices,info = optimize(-budget.h,-budget.cost,budget.allowed)
    signs = torch.tensor([0.,1.,-1.], device=delta.device, dtype=torch.float64)
    coords = {a:signs[torch.as_tensor(v,device=delta.device)]*budget.length for a,v in indices.items()}
    return budget.axes,coords,info
