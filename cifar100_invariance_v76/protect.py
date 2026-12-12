"""Transport previous moments without changing new columns or centroid scores."""
from copy import deepcopy
import torch
from torch.nn import functional as F


def polar(c):
    u,_,v = torch.linalg.svd(c,full_matrices=False)
    return u@v


def orthogonal(c,fixed,random=False):
    d = c.shape[0]
    if fixed is None:
        return polar(c),0
    a = F.normalize(fixed,dim=0)
    u,s,_ = torch.linalg.svd(a,full_matrices=True)
    rank = int((s>max(a.shape)*torch.finfo(s.dtype).eps*s[0]).sum())
    if random:
        gen = torch.Generator(device="cpu").manual_seed(7619)
        u = torch.linalg.qr(torch.randn(d,rank,dtype=c.dtype,generator=gen).to(c.device),
                            mode="complete").Q
    v,z = u[:,:rank],u[:,rank:]
    return v@v.T+z@polar(z.T@c@z)@z.T,rank


def append(head,x,labels,k):
    out = deepcopy(head)
    out.observe(x,labels,k)
    return out


@torch.no_grad()
def constrained(head,source,dest,labels,k,mode):
    assert mode in ("protect","random","ordinary","columns")
    ref = append(head,dest,labels,k)
    z = ref.coef[:,-10:]
    old_sum = head.rhs.sum(1,keepdim=True)
    fixed = torch.cat((old_sum,z,head.gram@z),1)
    if mode=="columns":
        fixed = torch.cat((old_sum,z),1)
    if mode=="ordinary":
        fixed = None
    x,y = (F.normalize(v.double(),dim=1) for v in (source,dest))
    group = F.one_hot(labels%10,10).double()
    counts = group.sum(0)[:,None]
    means = (group.T@y)/counts
    x = x-group@((group.T@x)/counts)
    yc = y-group@means
    c = x.T@yc
    rho = x.square().sum()/x.shape[1]
    c.diagonal().add_(rho)
    q,rank = orthogonal(c,fixed,mode=="random")
    eye = torch.eye(len(q),dtype=q.dtype,device=q.device)
    assert (q.T@q-eye).abs().max()<1.e-8
    out = deepcopy(head)
    out.gram.copy_(q.T@out.gram@q)
    out.rhs.copy_(q.T@out.rhs)
    out.observe(dest,labels,k)
    d = out.coef-ref.coef
    b = out.intercept-ref.intercept
    drift = means@d+b
    err = float(drift.abs().max())
    slope = float(max(d[:,-10:].abs().max(),b[-10:].abs().max()))
    if mode=="protect":
        assert max(err,slope)<1.e-8
    full = (x-yc).square().sum().clamp_min(1.e-20)
    ratio = float(((x@q-yc).square().sum()+rho*(q-eye).square().sum())/full)
    assert ratio<1.+1.e-8
    center = float((yc@d).square().sum())
    mean = float((counts*drift.square()).sum())
    residual = float((y@d+b).square().sum())
    assert abs(mean+center-residual)<1.e-8*max(1.,residual)
    return out,dict(rank=rank,ratio=ratio,centroid=err,new_rows=slope,mean=mean,
                    within=center,total=residual)


@torch.no_grad()
def diagnostic(x,labels,ref,out):
    before,after = ref(x),out(x)
    k = before.size(1)-10
    true = before.gather(1,labels[:,None]).ravel()
    m = true-before[:,:k].amax(1)
    loss = (after[:,:k]-before[:,:k]).amax(1)
    valid = before.argmax(1)==labels
    stable = valid&(m>loss+1.e-7)
    assert not bool((stable&(after.argmax(1)!=labels)).any())
    return dict(initial=int(valid.sum()),certified=int(stable.sum()),
                retained=int((valid&(after.argmax(1)==labels)).sum()),size=len(x))
