"""Redistribute available endpoint slack on one fixed-radius rotation at a time."""
from pathlib import Path
import math
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"transfer_reserve_v161"))
from solver import support,normalize,OLD

NEW=("within","outside","probe_in","probe_out")


def restricted(terms,radians,reserve,minimum,cfg):
    """Normalized first-order problem in a product of skew block balls."""
    names=NEW+OLD
    x,cap=normalize({s:terms[s] for s in names})
    assert math.isfinite(radians) and radians>0
    assert all(reserve[n]>=0 and math.isfinite(reserve[n]) for n in OLD)
    if float(cap.min())<=1.e-30:
        return None,dict(status="zero")
    # No normalized block can realize a response below -1.
    rhs=np.maximum(-1.,np.array([-reserve[s]/(radians*float(cap[i])) for i,s in enumerate(OLD,len(NEW))]))
    result=support(x,len(NEW),rhs)
    if result is None:
        return None,dict(status="nonfinite")
    d,weights,gains,lower,upper,success=result
    slack=float(np.min(gains[len(NEW):]-rhs))
    gap=upper-lower
    status="solved"
    if slack<-cfg["slack_tolerance"]:
        status="floor"
    elif abs(gap)>cfg["gap_tolerance"]:
        status="gap"
    elif lower<=0 or lower+cfg["gap_tolerance"]<minimum:
        status="gain"
    proof=dict(status=status,solver_success=success,lower=lower,upper=upper,gap=gap,slack=slack,
        floors=dict(zip(OLD,rhs.tolist())),gains=dict(zip(names,gains.tolist())),
        weights=dict(zip(names,weights.tolist())),scale=dict(zip(names,cap.tolist())))
    if status!="solved":
        return None,proof
    assert float(d.flatten(1).norm(dim=1).max())<=1.+1.e-9 and torch.isfinite(d).all()
    return d,proof


def coefficients(proof,free,p):
    # The product of unit balls is convex. The predicted minimum is concave.
    return min((1-p)*proof["derivative"][s]+p*free["gains"][s] for s in NEW)
