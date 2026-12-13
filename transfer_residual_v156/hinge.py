"""One-sided protection of three auxiliary directions in the allowed finite action set."""
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.optimize import linprog,OptimizeWarning
import torch
from torch.nn import functional as F

prior_dir=Path(__file__).resolve().parents[1]/"transfer_memory_v155"
sys.path.insert(0,str(prior_dir))
from decision import PlaneCosts,select,optimize


def winners(z,y,new):
    """Return losses on currently won comparisons, with integer-index tie breaking."""
    assert torch.isin(y,new).all()
    target=z.gather(1,y[:,None]).flatten()
    local=z.index_select(1,new)
    val,slot=local.masked_fill(new[None,:]==y[:,None],-torch.inf).max(1)
    def protect(score,rival):
        won=(target>score)|((target==score)&(y<rival))
        return F.softplus(score-target)*won,won
    return protect(val,new[slot]),protect(*z.index_fill(1,new,-torch.inf).max(1))


def value(s):
    return float(min(s[:2])+np.minimum(0.,s[2:]).sum())


def solve(gains,allowed,initial,rounds=48,tolerance=1.e-7):
    arr=np.asarray(gains,dtype=np.float64)
    k,n,m=arr.shape
    assert k>=3 and np.isfinite(arr).all() and allowed.shape==(n,m)
    assert allowed[:,0].all() and (arr[:,:,0]==0).all()
    idx=np.arange(n)
    assert allowed[idx,initial].all()
    capacities=np.where(allowed[None,:,:],arr,-np.inf).max(2).sum(1)
    if min(capacities)<=0:
        return np.zeros(n,dtype=int),dict(lower=0.,upper=0.,degenerate=True,iterations=0)
    unit=arr/capacities[:,None,None]
    def scores(x):
        return unit[:,idx,x].sum(1)
    x=initial.copy()
    lower,upper=value(scores(x)),1.
    if lower<0.:
        x=np.zeros(n,dtype=int)
        lower=0.
    weights=np.r_[.5,.5,np.zeros(k-2)]
    cuts=[np.r_[scores(initial),-1.]]
    for counter in range(1,rounds+1):
        reward=np.einsum("a,ajl->jl",weights,unit)
        choice=np.where(allowed,reward,-np.inf).argmax(1)
        s=scores(choice)
        upper=min(upper,float(weights@s))
        if value(s)>lower:
            x,lower=choice,value(s)
        assert lower<=upper+1.e-8
        if upper-lower<=tolerance or counter==rounds:
            break
        cuts.append(np.r_[s,-1.])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options.*")
            sol=linprog(np.r_[np.zeros(k),1.],A_ub=cuts,b_ub=np.zeros(len(cuts)),
                         A_eq=np.r_[1.,1.,np.zeros(k-1)][None,:],b_eq=[1.],
                         bounds=[(0,1)]*k+[(0,None)],method="highs-ds",
                         options={"threads":1,"primal_feasibility_tolerance":1.e-9,
                                  "dual_feasibility_tolerance":1.e-9})
        assert sol.success,sol.message
        weights=np.clip(sol.x[:-1],0.,1.)
        weights[:2]/=weights[:2].sum()
    assert allowed[idx,x].all() and abs(value(scores(x))-lower)<1.e-8
    return x,dict(lower=lower,upper=max(upper,lower),iterations=counter,degenerate=False)


def actions(costs,cfg):
    g=costs.gains
    choices,cert=optimize(g["teacher"],g["new"],costs.allowed)
    result={k:choices[k] for k in ("fixed","maximin")}
    bounds={"maximin":dict(lower=cert["lower"],upper=cert["upper"],iterations=None,
             degenerate=min(cert["capacity_old"],cert["capacity_new"])<=0)}
    for name,terms in cfg["channels"].items():
        cols=[g[k] for k in ["teacher","new"]+terms]
        if name=="equal":
            choice,info=select(cols,costs.allowed,cfg["rounds"],cfg["dual_tolerance"])
        else:
            choice,info=solve(cols,costs.allowed,choices["maximin"],cfg["rounds"],cfg["dual_tolerance"])
        result[name],bounds[name]=choice,info
    assert list(result)==cfg["arms"][1:]
    return result,bounds
