"""A mirrored, one-sided score on initial cross-group mistakes."""
import torch
from torch.nn import functional as F


def target(z,y,new):
    assert torch.isin(y,new).all()
    correct=z.gather(1,y[:,None]).flatten()
    rival,col=z.index_fill(1,new,-torch.inf).max(1)
    miss=(correct<rival)|((correct==rival)&(y>col))
    # Minimizing minus softplus(margin) on misses rewards near-boundary repairs.
    return -(F.softplus(correct-rival)*miss).sum(),miss


def admissible(name,k,ref):
    if name=="full_new":
        return k["new"]>=ref["new"]
    if name=="split_repair":
        return all(k[s]>=ref[s] for s in ("repairL","repairR"))
    if name=="repair":
        return k["repairL"]+k["repairR"]>=ref["repairL"]+ref["repairR"]
    return True


def limits(name,before):
    floors={0:0. if name=="free" else float(before[0]),1:0.}
    if name=="full_new":
        floors[1]=float(before[1])
    if name=="split_repair":
        floors.update({k:float(before[k]) for k in (5,6)})
    if name=="repair":
        floors[7]=float(before[7])
    return floors
