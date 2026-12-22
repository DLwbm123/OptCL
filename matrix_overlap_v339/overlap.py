"""Blockwise excess energy in a compact history basis. Only PyTorch is required."""
import math
import torch
from torch.nn.utils.rnn import pad_sequence


def _basis(factor):
    """Coalesce repeated eigenvalues. Index -1 of the block grid is the complement."""
    m, k = factor.shape
    if not k or not factor.count_nonzero():
        return factor.new_empty((m,0)), [0], [0.], [m]
    q, r = torch.linalg.qr(factor.double(), mode="reduced")
    eig, rot = torch.linalg.eigh(r @ r.T)
    vals = eig.tolist()
    peak = vals[-1]
    start = next(i for i,x in enumerate(vals) if x > peak*1.e-10)
    u = q @ rot[:,start:]
    labels, groups = [], []
    for x in vals[start:]:
        if not groups or x-groups[-1][0] > 1.e-12*peak:
            groups.append([])
        labels.append(len(groups)-1)
        groups[-1].append(x)
    sizes = [len(g) for g in groups]
    eigen = [sum(g)/len(g) for g in groups]
    return u.to(factor), labels+[len(groups)], eigen+[0.], sizes+[m-u.shape[1]]


def prepare(left, right, penalty, like):
    """Compute once per task from two compact factors, never from training examples."""
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("penalty must be finite and nonnegative")
    if like.shape != (left.shape[0],right.shape[0]):
        raise ValueError("history and matrix sizes disagree")
    u, i, l, a = _basis(left.to(like))
    v, j, r, b = _basis(right.to(like))
    # An explicit small aggregation keeps repeated eigenspaces independent of basis choice.
    ids = [x*len(r)+y for x in i for y in j]
    shape = [x*y/like.numel() for x in a for y in b]
    weights = [penalty*(x+y) for x in l for y in r]
    agg = torch.zeros(len(weights),len(ids),dtype=torch.float64)
    agg[ids,torch.arange(len(ids))]=1.
    return (u,v,agg.to(like.device),like.new_tensor(weights,dtype=torch.float64),
            like.new_tensor(shape,dtype=torch.float64).sqrt())


def _inner(a,b):
    x,y,z=a
    f,g,h=b
    row=(y*g).sum(1).double()
    col=(z*h).sum(0).double()
    return (x*f).sum().double(),row,col


def moments(p,g,plan):
    """Compute all block Gram pairs without constructing any full orthogonal complements."""
    u,v,agg,weight,allowance=plan
    x=(p,u.T@p,p@v)
    y=(g,u.T@g,g@v)
    s=x[1]@v
    t=y[1]@v

    def gram(a,b,c):
        joint=c.double()
        full,row,col=_inner(a,b)
        bottom=col-joint.sum(0)
        corner=full-row.sum()-bottom.sum()
        top=torch.cat((joint,(row-joint.sum(1))[:,None]),1)
        last=torch.cat((bottom,corner.view(1)))
        table=torch.cat((top,last[None,:]),0)
        return agg@table.flatten()

    return torch.stack((gram(x,x,s*s),gram(x,y,s*t),gram(y,y,t*t),weight,allowance),dim=1)


def solve_batch(stats,iterations=36):
    """One multiplier per matrix. Only tiny padded block moments enter the bisection."""
    a,b,c,weight,r=pad_sequence(stats,batch_first=True).unbind(2)
    a,c=a.clamp_min(0.),c.clamp_min(0.)
    b=b.clamp(-(a*c).sqrt(),(a*c).sqrt())
    ps=a.sum(1,True).sqrt()
    gs=c.sum(1,True).sqrt()
    a=a/ps.square().clamp_min(1.e-150)
    b=b/(ps*gs).clamp_min(1.e-150)
    c=c/gs.square().clamp_min(1.e-150)
    # The donor radius is the length of the same proposal after the descent constraint.
    max_len=(a.sum(1,True)-b.sum(1,True).clamp_min(0.).square()).clamp_min(0.).sqrt()
    target=max_len*r
    inv=1./(1.+weight)

    def scale(t):
        norm=(a+t*(t*c-2.*b)).clamp_min(0.).sqrt()
        return inv+(1.-inv)*(target/norm.clamp_min(1.e-150)).clamp_max(1.)

    lo=torch.zeros_like(ps)
    unconstrained=scale(lo)
    violation=(unconstrained*b).sum(1,True).clamp_min(0.)
    upper=violation/(c*inv).sum(1,True).clamp_min(1.e-150)
    hi=upper
    if bool((upper>0.).any()):
        for _ in range(iterations):
            mid=.5*(lo+hi)
            positive=((b-mid*c)*scale(mid)).sum(1,True)>0.
            lo,hi=torch.where(positive,mid,lo),torch.where(positive,hi,mid)
    # Last column bounds the relative multiplier error for exact moment arithmetic.
    return scale(hi), (hi*ps/gs.clamp_min(1.e-150)).flatten(), (hi-lo).flatten()


def reconstruct(p,g,plan,coeff,multiplier):
    u,v,agg,w,_=plan
    s=(coeff[:len(w)]@agg).view(u.shape[1]+1,v.shape[1]+1).to(p)
    row=s[:-1,-1:]-1.
    col=s[-1:,:-1]-1.
    both=s[:-1,:-1]-1.-row-col
    q=p-g*multiplier.to(p)
    a=u.T@q
    x=q + u@(row*a) + ((q@v)*col + u@(both*(a@v)))@v.T
    # Repair any positive residual from finite precision. Projection cannot increase
    # the distance to the exact feasible solution in the Frobenius metric.
    residual=(x*g).sum().clamp_min(0.)
    return x-g*(residual/g.square().sum().clamp_min(torch.finfo(p.dtype).tiny))


def solve(p,g,plan):
    alpha,nu,width=solve_batch([moments(p,g,plan)])
    return reconstruct(p,g,plan,alpha[0],nu[0]),nu[0],width[0]
