"""Independent magnitude-matched controls for the two-panel lower envelope."""
from pathlib import Path
import sys
import numpy as np
import torch

main_dir=Path(__file__).resolve().parent.parent/"transfer_consensus_v157"
sys.path.insert(0,str(main_dir))
from calibrate import actions,solve,total


def match(x,y,blocks):
    assert x.shape==y.shape and sum(blocks)==len(x)
    def scale(k,r):
        return k*(r/k.norm().clamp_min(1e-30))
    left,right=[],[]
    for g,h in zip(x.split(blocks),y.split(blocks)):
        small=torch.minimum(g.norm(),h.norm())
        left.append(scale(g,small))
        right.append(scale(h,small))
    return torch.cat(left),torch.cat(right)


def controls(gap,cap,blocks,pool,seed):
    """Charge the controls the same amount as worst at the unadjusted action."""
    cost=total(gap,pool)
    step=np.stack([np.zeros_like(cap),cap,cap],1)
    rng=np.random.default_rng(seed)
    index=np.concatenate([rng.permutation(length)+offset for length,offset in
                          zip(blocks,np.r_[0,np.cumsum(blocks)[:-1]])])
    shuffled=gap[index]
    fallback=bool(cost>0 and total(shuffled,pool)==0.)
    def rebalance(a):
        return a*(cost/total(a,pool)) if cost else np.zeros_like(a)
    debit=dict(length=rebalance(step),permuted=rebalance(step if fallback else shuffled),
               no_memory=gap)
    for array in debit.values():
        assert abs(total(array,pool)-cost)<1.e-9*(1.+cost)
    return debit,dict(control_cost=cost,control_fallback=fallback)


def choices(costs,cfg,seed):
    assert cfg["arms"][6:10]==["worst","length","permuted","no_memory"]
    ref,bounds,meta,deb=actions(costs,dict(cfg,arms=cfg["arms"][:7]),seed)
    extra,report=controls(deb["worst"],costs.cap.cpu().numpy(),costs.axes.lengths,
                          ref["pool"],seed+cfg["permutation_offset"])
    meta.update(report)
    deb.update(extra)
    p=(costs.gains["crossL"]+costs.gains["crossR"])/2
    for name,debit in extra.items():
        terms=["teacher","new"]+([] if name=="no_memory" else ["memory"])+["safe_in"]
        cap=[costs.scalars[k] for k in terms]+[meta["capacity"]]
        if min(cap)<=0:
            ref[name]=np.zeros(len(p),dtype=np.int64)
            bounds[name]=dict(lower=0.,upper=0.,iterations=0,degenerate=True)
        else:
            unit=np.stack([costs.gains[k] for k in terms]+[p-debit])/np.asarray(cap)[:,None,None]
            ref[name],bounds[name]=solve(unit,costs.allowed,ref["maximin"],cfg["rounds"],cfg["dual_tolerance"])
    assert list(ref)==cfg["arms"][1:10]
    return ref,bounds,meta,deb


def diagnostic_actions(costs,indices,records,w,drift,guard,signals,cfg):
    axes=costs.axes
    def used(a):
        x=costs.chord(indices[a])
        return x if records[a]["accepted"] else x*0.
    a,b=match(used("pool"),used("worst"),axes.lengths)
    even,odd=axes.components(guard)
    scale=axes.scale.masked_fill(axes.scale==0,1.)
    result,report={},{}
    for label,factor in (("matched",1.),("half",.5)):
        radii=[]
        for branch,x in (("pool",a),("worst",b)):
            name=label+"_"+branch
            y=x*factor
            assert (y.abs()<=costs.cap+1.e-10).all()
            u=y/scale
            plane=-.5*u.square()*even+u*(1.-.25*u.square()).sqrt()*odd
            proposed=w+axes.change(y).float()
            assert torch.isfinite(proposed).all()
            step=(proposed-w).double()
            err=float((drift.double()+step).norm()/drift.double().norm()-1.)
            assert abs(err)<1.e-5
            native=float(guard.double()@step)
            gains=[float(-signals[k].double()@step) for k in ("teacher","new")]
            radii.append(torch.stack([z.norm() for z in step.split(axes.sizes)]))
            result[name]=proposed
            report[name]=dict(norm=float(step.norm()),err=err,native=native,
                teacher=gains[0],new=gains[1],aggregate_ok=native<=0 and min(gains)>=0.,
                positive_planes=int((plane>1.e-12).sum()),active=int((y!=0).sum()))
        dif=(radii[0]-radii[1]).abs()
        error=float(dif.norm()/radii[0].norm().clamp_min(1.e-20))
        assert error<1.e-4
        report[label+"_mismatch"]=error
    assert list(result)==cfg["gate"]["diagnostics"]
    return result,report
