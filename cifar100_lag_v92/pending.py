"""Deferred moment commit. Only an old snapshot and disjoint summary are needed."""
import torch
from torch.nn import functional as F
from copy import deepcopy


def summarize(x,labels):
    f=F.normalize(x.double(),dim=1)
    y=F.one_hot(labels%10,10).double()
    return f.T@f,f.T@y,y.sum(0)


def finish(head,pending,q):
    """Move old moments to the pending task's exit, then add it exactly once."""
    h=deepcopy(head)
    k=int(head.active)
    if k:
        h.gram.copy_(q.T@head.gram@q)
        h.rhs.copy_(q.T@head.rhs)
    g,r,c=pending
    h.gram.add_(g)
    h.rhs[:,k:k+10].copy_(r)
    h.counts[k:k+10].copy_(c)
    h.active.fill_(k+10)
    h.fit()
    assert abs(float(h.gram.trace()-h.counts.sum()))<1.e-6
    return h


@torch.no_grad()
def before(old_snapshot,loader):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        old_snapshot.eval()
        return torch.cat([old_snapshot(x).float() for x,_ in loader])


def angle(x,ref,labels,within):
    from response_optimizer.frame import rotation
    return rotation(x,ref,labels,within)[0]
