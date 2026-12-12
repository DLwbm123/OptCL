from copy import deepcopy
import torch
from torch.nn import functional as F


@torch.no_grad()
def carry(head,source,dest,labels,center):
    x = F.normalize(source.double(),dim=1)
    y = F.normalize(dest.double(),dim=1)
    if center:
        group = F.one_hot(labels%10,10).double()
        for a in (x,y):
            a.sub_(group@((group.T@a)/group.sum(0)[:,None]))
    c = x.T@y
    c.diagonal().add_(x.square().sum()/x.shape[1])
    u,_,vh = torch.linalg.svd(c,full_matrices=False)
    q = u@vh
    assert (q.T@q-torch.eye(len(q),device=q.device)).abs().max()<1.e-8
    out = deepcopy(head)
    out.gram.copy_(q.T@head.gram@q)
    out.rhs.copy_(q.T@head.rhs)
    out.coef = out.intercept = None
    residual = float((x@q-y).norm()/(x-y).norm().clamp_min(1.e-12))
    assert residual<=1.+1.e-8
    assert torch.allclose(out.gram.trace(),head.gram.trace(),rtol=1.e-9)
    assert torch.allclose(out.rhs.norm(),head.rhs.norm(),rtol=1.e-9)
    return out,residual
