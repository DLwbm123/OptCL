"""New rows with an inductive margin on the class means stored at commitment."""
from math import log
import numpy as np
from scipy.optimize import nnls
import torch
from torch.nn import functional as F

WIDTH=10
MARGIN=2*log(WIDTH-1)


def solve_shift(precision,lower):
    """Minimize z'Hz over z>=lower. The precision is the new class principal block."""
    h=precision.cpu().numpy()
    g=lower.cpu().numpy()
    r=np.linalg.cholesky(h).T
    slack,_=nnls(r,-r@g,maxiter=1000)
    z=g+slack
    grad=h@z
    error=max(float(np.abs((grad*slack)).max()),max(0.,float(-grad.min())))
    error/=max(1.,float(np.linalg.norm(h))*np.linalg.norm(z)**2)
    assert error<1.e-7
    return lower.new_tensor(z),error


def centered(target):
    return target-target.mean(-1,keepdim=True)


def extension(means,cov,rhs,response):
    """Unpenalized intercept. R maps each vector of mean responses to minimum energy weights."""
    diff=means[1:]-means[:1]
    chol=torch.linalg.cholesky(cov)
    free=torch.cholesky_solve(rhs,chol)
    white=torch.linalg.solve_triangular(chol,diff.T,upper=False)
    q,r=torch.linalg.qr(white,mode="reduced")
    norms=r.diagonal().abs()
    if len(norms)<len(diff) or norms.min()<=norms.max()*1.e-12:
        raise ArithmeticError("mean responses require affinely independent centers")
    inverse=torch.linalg.solve_triangular(r,torch.eye(len(r),device=r.device,dtype=r.dtype),upper=True)
    v=inverse@inverse.T
    lift=torch.linalg.solve_triangular(chol.T,q@inverse.T,upper=True)
    lift=torch.cat((-lift.sum(1,keepdim=True),lift),dim=1)
    weights=free+lift@(response-means@free)
    bias=(response-means@weights).mean(0)
    return weights,bias,lift,v


def features(x,y):
    one=F.one_hot(y,WIDTH).double()
    count=one.sum(0)
    assert float(count.min())>0 and float(count.max())==float(count.min())
    mean=one.T@x/count[:,None]
    u=x-mean[y]
    return one,count,mean,u


def margin_at_means(m,w,b):
    scores=m@w.double()+b.double()
    true=scores.diagonal().clone()
    scores.fill_diagonal_(-torch.inf)
    return float((true-scores.amax(1)).min())


def robust_radius(means,w,b,scatter,n):
    """Exact sign-change radii of affine scores for a pooled feature ellipsoid."""
    w=w.double()
    a=scatter/n
    a=a.clone()
    a.diagonal().add_((a.trace()/len(a)).clamp_min(1.e-14))
    g=w.T@a@w
    sq=g.diagonal()[:,None]+g.diagonal()[None,:]-g-g.T
    scores=means@w+b.double()
    gaps=scores.diagonal()[:,None]-scores
    assert torch.isfinite(gaps).all() and (sq.fill_diagonal_(1)>0).all()
    radii=(gaps/sq.sqrt()).fill_diagonal_(torch.inf).amin(1)
    return float(radii.min()),float(radii.median())


@torch.no_grad()
def fit(x,y,target,book,mode,exit_head=True):
    """book stores old (non-normalized) moments, associated rows and a score histogram."""
    x=x.double()
    one,count,mu,u=features(x,y)
    d=x.shape[1]
    n=0 if not book else len(book["mean"])
    z=centered(target.double())
    z=z-(one.T@z/count[:,None])[y]
    if mode=="silent":
        z.zero_()
    bare=mode=="bare"
    scatter=u.T@u
    means=mu
    if n:
        assert float(count.min())==book["n"]
        means=torch.cat((book["mean"],mu))
        scatter+=book["scatter"]
    design=mu if bare else means
    cov=u.T@u if bare and n else scatter.clone()
    cov.diagonal().add_((cov.trace()/d).clamp_min(1.e-14))
    contrast=centered(torch.eye(WIDTH,dtype=x.dtype,device=x.device))*MARGIN
    response=F.pad(contrast,(0,0,len(design)-WIDTH,0))
    w,b,lift,v=extension(design,cov,u.T@z,response)
    err=float((design@w+b-response).abs().max())
    if not err<1.e-6 or not torch.isfinite(w).all():
        raise ArithmeticError(f"contrast solve failed ({len(design)} centers, {err:g})")
    log=dict(residual=err)
    shift=x.new_full((WIDTH,),MARGIN/WIDTH)
    if exit_head:
        if n:
            old=mu@book["w"].double()+book["b"].double()
            shift+=old.amax(1).clamp_min(0.)
        if n and not bare:
            # v is indexed by classes 1..k-1. The first class is historical.
            p=v[-WIDTH:,-WIDTH:]
            size=shift@p@shift
            shift,kkt=solve_shift(p,shift)
            log.update(kkt_shift=kkt,ratio=float((shift@p@shift)/size))
            delta=lift[:,-WIDTH:]@shift
            offset=(F.pad(shift,(n,0))-design@delta).mean()
        else:
            # With only the ten current means the least energy common score is constant.
            delta=x.new_zeros(d)
            offset=shift.max()
        w=w+delta[:,None]
        b=b+offset
    w,b=w.float().contiguous(),b.float()
    log["spread"]=float((centered(design@w.double()+b.double())-response).abs().max())
    assert torch.isfinite(w).all() and torch.isfinite(b).all()
    if not exit_head:
        return w,b,None,log
    old_energy=0.
    ww,bb=w,b
    if n:
        old_val=book["mean"]@w.double()+b.double()
        old_energy=float((w.double()*(book["scatter"]@w.double())).sum()+count[0]*old_val.square().sum())
        log.update(old_max=float(old_val.abs().max()),energy=old_energy)
        ww,bb=torch.cat((book["w"],w),1),torch.cat((book["b"],b))
    # The following certificate uses only fixed-coordinate training summaries.
    # All diagnostics use the stored float32 parameters, evaluated in float64.
    scores=x@ww.double()+bb.double()
    truth=scores.gather(1,(y+n)[:,None])
    scores.scatter_(1,(y+n)[:,None],-torch.inf)
    thresholds=x.new_tensor([i/16*MARGIN for i in range(1,17)])
    bad=((truth<=scores.amax(1,keepdim=True)) | (truth<=thresholds)).sum(0)
    debt=old_energy
    if n:
        bad=bad+book["bad"]
        debt+=book["debt"]
    bound,idx=((bad+debt/thresholds.square())/(len(means)*count[0])).min(0)
    next_book=dict(mean=means,scatter=scatter,w=ww,b=bb,n=int(count[0]),bad=bad,debt=debt)
    gap=margin_at_means(means,ww,bb)
    radius,median=robust_radius(means,ww,bb,scatter,len(means)*count[0])
    log.update(margin=gap,bound=float(bound),threshold=float(thresholds[idx]),
               debt=debt,bad=int(bad[idx]),n=int(count[0])*len(means),
               min_radius=radius,median_radius=median)
    return w,b,next_book,log
