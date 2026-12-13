"""Extract the dynamic direction without a persistent full-gradient control."""
import torch
from summary_state import rebuild,nbytes


def recover(memory,params,drift):
    """Read only rank-one factors and mean log odds. The dense ablation is absent in T2."""
    assert memory.full_static is None
    scores=torch.stack(memory.intercept)
    chunks=drift.split([p.numel() for p in params])
    blocks=[x.reshape(len(p),-1) for x,p in zip(chunks,params)]
    def shift(row):
        return sum(s*(a.float()@(d@b.float())) for d,(a,b,s) in zip(blocks,row))
    future=scores+torch.stack([shift(row) for row in memory.factors])
    weights=future.sigmoid()
    assert weights.sum()>1.e-30
    weights=weights/weights.sum()
    direction=torch.zeros_like(drift)
    for w,row in zip(weights,memory.factors):
        direction.add_(torch.cat([rebuild(t).flatten() for t in row])*w)
    size=nbytes(scores)+sum(nbytes(v) for row in memory.factors for t in row for v in t)
    return direction,dict(bytes=size,classes=len(scores),energy=sum(memory.energy)/len(scores))
