"""Split-panel calibration of finite cross-task gains. No access to readout data."""
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

prev=Path(__file__).resolve().parents[1]/"transfer_residual_v156"
sys.path.insert(0,str(prev))
from hinge import value, optimize, PlaneCosts, winners


def halves(ids,classes):
    """Input sequence is a succession of rows containing one example of each class."""
    assert len(ids)%classes==0
    pos=np.arange(len(ids))
    flag=(pos//classes+pos%classes)%2
    x,y=(ids[pos[flag==k].tolist()] for k in (0,1))
    assert len(x)==len(y) and set(x.tolist()).isdisjoint(y.tolist())
    assert set(x.tolist())|set(y.tolist())==set(ids.tolist())
    return x,y


def total(scores,idx):
    return float(scores[np.arange(len(idx)),idx].sum())


def peak(scores,mask):
    return float(np.where(mask,scores,-np.inf).max(1).sum())


def penalties(left,right,a,b,step,blocks,seed):
    """Equal total debits on the two pilots. Return no sample-level artifacts."""
    pooled=(left+right)/2
    half=(left-right)/2
    gap=np.abs(half)
    assert sum(blocks)==len(gap) and np.isfinite(gap).all()
    own=(total(left,a)+total(right,b))/2
    other=(total(right,a)+total(left,b))/2
    debt=max(0.,total(half,a)-total(half,b))
    assert abs(debt-max(0.,own-other))<=1.e-10*(1+abs(own)+abs(other))
    def mass(arr):
        return total(arr,a)+total(arr,b)
    gamma=debt/mass(gap) if mass(gap)>0 else 0.
    assert 0.<=gamma<=1.+1.e-10
    length=np.stack([np.zeros_like(step),step,step],axis=1)
    assert debt==0. or mass(length)>0.
    def calibrate(arr):
        return arr*(debt/mass(arr)) if debt else np.zeros_like(arr)
    rng=np.random.default_rng(seed)
    order=np.concatenate([rng.permutation(block)+offset for block,offset in
                          zip(blocks,np.r_[0,np.cumsum(blocks)[:-1]])])
    shuffled=gap[order]
    fallback=bool(debt>0 and mass(shuffled)==0.)
    primary=gamma*gap
    debit=dict(pool=np.zeros_like(gap),length=calibrate(length),
               permuted=calibrate(length if fallback else shuffled),worst=gap,
               no_memory=primary,consensus=primary)
    for k in ("length","permuted","consensus"):
        assert abs(mass(debit[k])-debt)<1.e-9*(1+debt)
    assert np.allclose(pooled-gap,np.minimum(left,right),atol=1.e-11)
    info=dict(own=own,other=other,debt=debt,gamma=gamma,total_uncertainty=mass(gap),
              fallback=fallback,different=int((a!=b).sum()),calibrated_pilots=mass(pooled-primary)/2)
    return pooled,debit,info


def solve(unit,allowed,initial,rounds=48,tolerance=1.e-7):
    """The input has already been scaled using the common, pre-debit capacities."""
    k,n,m=unit.shape
    assert k>=3 and allowed.shape==(n,m) and allowed[:,0].all()
    assert np.isfinite(unit).all() and (unit[:,:,0]==0).all()
    assert allowed[np.arange(n),initial].all()
    def score(x):
        return unit[:,np.arange(n),x].sum(1)
    zero=np.zeros(n,dtype=np.int64)
    best=initial.copy() if value(score(initial))>=0 else zero
    lower=value(score(best))
    upper=1.
    w=np.r_[.5,.5,np.zeros(k-2)]
    cuts=[np.r_[score(initial),-1.]]
    for count in range(1,rounds+1):
        rewards=np.einsum("k,kij->ij",w,unit)
        x=np.where(allowed,rewards,-np.inf).argmax(1)
        s=score(x)
        upper=min(upper,float(w@s))
        if value(s)>lower:
            best,lower=x,value(s)
        assert lower<=upper+1.e-8
        if upper-lower<=tolerance or count==rounds:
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
        w=np.clip(sol.x[:-1],0.,1.)
        w[:2]/=w[:2].sum()
    assert allowed[np.arange(n),best].all()
    return best,dict(lower=lower,upper=max(upper,lower),iterations=count,degenerate=False)


def actions(costs,cfg,seed):
    g=costs.gains
    mask=costs.allowed
    ref,cert=optimize(g["teacher"],g["new"],mask)
    a,b=(optimize(g["teacher"+k],g["new"+k],mask)[0]["maximin"] for k in ("L","R"))
    p,deb,meta=penalties(g["crossL"],g["crossR"],a,b,costs.cap.cpu().numpy(),
                         costs.axes.lengths,seed+cfg["permutation_offset"])
    cap=meta["capacity"]=peak(p,mask)
    meta["debt_fraction"]=meta["debt"]/cap if cap>0 else None
    meta["pool_rebatch_error"]=float(np.max(np.abs(p-g["safe_out"])))
    result={k:ref[k] for k in ("fixed","maximin")}
    bounds={"maximin":dict(lower=cert["lower"],upper=cert["upper"],iterations=None,
             degenerate=min(cert["capacity_old"],cert["capacity_new"])<=0)}
    for name in cfg["arms"][3:]:
        terms=["teacher","new"]+([] if name=="no_memory" else ["memory"])+["safe_in"]
        cross=g["safe_out"] if name=="residual" else p-deb[name]
        limits=[costs.scalars[k] for k in terms]+[costs.scalars["safe_out"] if name=="residual" else cap]
        if min(limits)<=0.:
            result[name]=np.zeros(len(mask),dtype=int)
            bounds[name]=dict(lower=0.,upper=0.,iterations=0,degenerate=True)
        else:
            unit=np.stack([g[k] for k in terms]+[cross])/np.asarray(limits)[:,None,None]
            result[name],bounds[name]=solve(unit,mask,ref["maximin"],cfg["rounds"],cfg["dual_tolerance"])
    assert list(result)==cfg["arms"][1:]
    return result,bounds,meta,deb
