"""Normalized multi-criterion selection on a Cartesian product of finite plane choices."""
import math
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"transfer_cone_v154"))
from balance import Budget, optimize


def select(gains,allowed,rounds=48,tolerance=1.e-7):
    """Return only a deterministic feasible action. Mixtures are used for bounds."""
    arr = np.asarray(gains,dtype=np.float64)
    k,n,m = arr.shape
    assert k>=2 and allowed.shape==(n,m) and allowed[:,0].all() and (arr[:,:,0]==0).all()
    assert np.isfinite(arr).all()
    capacities = np.where(allowed[None,:,:],arr,-np.inf).max(2).sum(1)
    chosen = np.zeros(n,dtype=np.int64)
    if min(capacities)<=0:
        return chosen,dict(lower=0.,upper=0.,iterations=0,degenerate=True)
    unit = arr/capacities[:,None,None]
    weights = np.ones(k)/k
    eye = np.arange(n)
    lower,upper = 0.,1.
    cuts = []
    for counter in range(1,rounds+1):
        value = np.einsum("j,jil->il",weights,unit)
        ix = np.where(allowed,value,-np.inf).argmax(1)
        scores = unit[:,eye,ix].sum(1)
        upper = min(upper, float(weights@scores))
        if min(scores)>lower:
            lower,chosen = float(min(scores)),ix
        assert lower<=upper+1.e-9
        if upper-lower<=tolerance or counter==rounds:
            break
        # epigraph of the largest of the known joint score vectors
        cuts.append(np.r_[scores,-1.])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options.*")
            lp = linprog(np.r_[np.zeros(k),1.],A_ub=cuts,b_ub=np.zeros(len(cuts)),
                A_eq=np.r_[np.ones(k),0.][None,:],b_eq=[1.],bounds=(0,None),
                method="highs-ds",options={"threads":1,"primal_feasibility_tolerance":1.e-9,
                                           "dual_feasibility_tolerance":1.e-9})
        assert lp.success,lp.message
        weights = np.maximum(lp.x[:-1],0.)
        weights /= weights.sum()
    assert allowed[eye,chosen].all()
    return chosen,dict(lower=lower,upper=max(upper,lower),iterations=counter,degenerate=False)


class PlaneCosts:
    def __init__(self,params,d,signals,guard,right,angle):
        initial = Budget(params,d,angle,right,signals["teacher"],guard,signals["new"])
        self.axes,self.allowed = initial.axes,initial.allowed
        self.cap = initial.length
        self.gains = dict(teacher=-initial.h,new=-initial.cost)
        alpha=math.radians(angle)
        for name,v in signals.items():
            if name in self.gains:
                continue
            even,odd = self.axes.components(v)
            a = (1-math.cos(alpha))*even
            b = math.sin(alpha)*odd
            self.gains[name] = torch.stack([torch.zeros_like(a),a-b,a+b],1).cpu().numpy()
        self.scalars = {k:float(np.where(self.allowed,v,-np.inf).max(1).sum())
                        for k,v in self.gains.items()}

    def solve(self,cfg):
        pair,ref = optimize(self.gains["teacher"],self.gains["new"],self.allowed)
        info = {"maximin":dict(lower=ref["lower"],upper=ref["upper"],iterations=None,
                               degenerate=min(ref["capacity_old"],ref["capacity_new"])<=0)}
        result = {k:pair[k] for k in ("fixed","maximin")}
        for name,terms in cfg["channels"].items():
            result[name],info[name] = select([self.gains[k] for k in terms],self.allowed,
                    cfg["rounds"],cfg["dual_tolerance"])
        return result,info

    def chord(self,ix):
        sign = torch.tensor([0.,1.,-1.],device=self.cap.device,dtype=torch.float64)
        return sign[torch.as_tensor(ix,device=sign.device)]*self.cap
