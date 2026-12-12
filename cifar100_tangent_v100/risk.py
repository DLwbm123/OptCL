"""Current class overlap with old classes, after quotienting out affine features."""
import torch
from torch.nn import functional as F


def history(base):
    k=int(base.active)
    if not k:
        return None
    means=base.rhs[:,:k].T/base.counts[:k,None]
    scatter=base.gram-base.rhs[:,:k]@means
    return means,(scatter+scatter.T)*.5,int(base.counts.sum())


def overlap(x,y,old,derivative=False):
    """Negative log of the mean equal-covariance Gaussian pair affinity."""
    labels=F.one_hot(y%10,10).double()
    n=labels.sum(0)
    mu=(labels.T@x)/n[:,None]
    within=x-labels@mu
    scatter=within.T@within
    count=len(x)
    if old is None:
        # A single task still has a within-set discrimination criterion to remember.
        left,right=torch.triu_indices(10,10,1,device=x.device)
        a,b=mu[left],mu[right]
    else:
        prior,s0,n0=old
        scatter=scatter+s0
        count+=n0
        a=mu.repeat_interleave(len(prior),dim=0)
        b=prior.repeat(10,1)
    cov=scatter/count
    d=len(cov)
    eye=torch.eye(d,dtype=x.dtype,device=x.device)
    reg=cov.trace()/d
    s=cov+eye*reg
    delta=a-b
    vec=torch.linalg.solve(s,delta.T).T
    logits=-(delta*vec).sum(1)/8
    value=logits.new_tensor(float(len(logits))).log()-torch.logsumexp(logits,0)
    if not derivative:
        return value
    mass=logits.softmax(0)[:,None]
    grad=vec*mass/4
    if old is None:
        pairs=(F.one_hot(left,10)-F.one_hot(right,10)).double()
        direct=pairs.T@grad
    else:
        direct=grad.reshape(10,-1,d).sum(1)
    h=-(vec.T@(mass*vec))/8
    h=(h+h.T)/2
    h=h+eye*(h.trace()/d)
    offset=direct/n[:,None]-2*mu@h/count
    ambient=labels@offset+2*x@h/count
    return value,ambient,labels,offset


def basis(x):
    # Work in the smaller feature Gram. The first column fits an intercept.
    a=torch.cat((torch.ones((len(x),1),device=x.device,dtype=x.dtype),x),dim=1)
    vals,rot=torch.linalg.eigh(a.T@a)
    use=vals>vals[-1]*1.e-12
    q=a@(rot[:,use]/vals[use].sqrt())
    # Refine the basis after a rank decision in ill-conditioned cases.
    q,_=torch.linalg.qr(q,mode="reduced")
    return q


@torch.no_grad()
def slope(z,y,old,ambient=False):
    value,full,labels,offset=overlap(z,y,old,True)
    q=basis(z)
    residual=labels-q@(q.T@labels)
    partial=residual@offset
    direct=full-q@(q.T@full)
    size=full.norm().clamp_min(1.e-20)
    diff=float((partial-direct).norm()/size)
    orth=float((q.T@partial).norm()/size)
    assert diff<1.e-6 and orth<1.e-7
    return (full if ambient else partial),q,dict(
        value=float(value),rank=q.size(1),identity=diff,orthogonality=orth,
        retention=float(partial.norm()/size),gradient_norm=float(size))


def new_value(x,entry,q,y,old):
    z=F.normalize(x.double(),dim=1)
    d=z-entry
    quotient=entry+(d-q@(q.T@d))
    return [float(overlap(v,y,old)) for v in (quotient,z)]
