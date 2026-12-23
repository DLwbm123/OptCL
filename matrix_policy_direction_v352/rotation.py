"""Change the direction while matching the projected length and first-order loss change."""
import torch
if __package__:
    from matrix_evidence.optimizer import descent, sketch
else:
    from lib.optimizer import descent, sketch

TOTALS=("count","degenerate","same","mismatch","rejected_bound","changed",
        "proposal_sq","center_sq","actual_sq","offset_sq","history_at_center","history_reduction",
        "work_scale","work_center","work_actual","positive_work","projected")
PEAKS=("length_error","work_error","bound_excess","quadratic_excess")


def matrix(t):
    return t if t.ndim==2 else t.flatten(1)


@torch.no_grad()
def metric(a,b,penalty,eps):
    x=a.double()
    y=b.double()
    # Sum of Frobenius bounds on the two Gram operators.
    upper=1.+penalty*((x.T@x).norm()+(y.T@y).norm())
    assert torch.isfinite(upper).item() and upper>=1.
    return a,b,(upper*(1.+eps)).float(),penalty


@torch.no_grad()
def constrain(w,p,g,geo,tolerance):
    """The reference is the no-history projected write representable at these weights."""
    a,b,upper,weight=geo
    c,v=descent(p,g,None)
    before=w+c
    base=before-w
    ng=g.norm()
    size=p.norm().clamp_min(1.e-25)
    normal=g/ng.clamp_min(1.e-25)
    parallel=(normal*base).sum()*normal
    radius=(base-parallel).norm()
    left,right=a.T@base,base@b
    grad=weight*(a@left+right@b.T)
    z=base-grad/upper
    q=z-normal*(normal*z).sum()
    nq=q.norm()
    bad=(radius<=1.e-7*size)|(nq<=1.e-7*size)
    trial=w+(parallel+q*(radius/nq.clamp_min(1.e-25)))
    d=trial-w
    delta=d-base
    dist=delta.square().sum()
    difflen=(d.norm()-base.norm()).abs()/size
    diffwork=(g*delta).sum().abs()/(ng*size).clamp_min(1.e-25)
    bound=2.*(grad*delta).sum()+upper*dist
    same=(dist==0)&~bad
    eligible=~(bad|same)
    off=eligible&((difflen>=tolerance)|(diffwork>=tolerance))
    reject=eligible&~off&(bound>0.)
    take=eligible&~off&(bound<=0.)
    result=torch.where(take,trial,before)
    actual=result-w
    # Record invalid arithmetic instead of replacing it silently with the reference.
    clean=torch.isfinite(bound)&torch.isfinite(difflen)&torch.isfinite(diffwork)
    flag=take.float()
    hist=weight*(left.square().sum()+right.square().sum())
    shift=weight*((a.T@delta).square().sum()+(delta@b).square().sum())
    decrease=-2.*(grad*delta).sum()-shift
    scale=hist.clamp_min(1.e-25)
    work=(g*actual).sum()
    stats=torch.stack([clean.float(),bad.float(),same.float(),off.float(),reject.float(),flag,
        size.square(),base.square().sum(),actual.square().sum(),flag*dist,hist,flag*decrease,
        size*ng,-(g*base).sum(),-work,work.clamp_min(0.),(v>0).float()])
    peaks=torch.stack([difflen,diffwork,bound.clamp_min(0.)/scale,(dist-decrease).clamp_min(0.)/scale])*flag
    return result,stats,peaks


class DirectionAdam(torch.optim.Adam):
    """One interleaved accumulator, dense FP32 weights and an Adam state across stages."""
    def __init__(self,params,options,span=160,rank=8,penalty=128.,tolerance=.001,eps=1.e-5):
        ps=list(params)
        self.mats=[p for p in ps if p.ndim>=2]
        assert self.mats and all(p.is_cuda and p.dtype==torch.float32 for p in ps)
        super().__init__(ps,capturable=True,fused=True,**options)
        self.cfg=span,rank,penalty,tolerance,eps
        self.closed=True

    @torch.no_grad()
    def open(self,priors):
        assert self.closed
        span,rank,penalty,tolerance,eps=self.cfg
        self.priors=priors["full"]
        assert len(self.priors)==len(self.mats)
        self.geom=[metric(a,b,penalty,eps) for a,b in self.priors]
        dev=self.mats[0].device
        self.initial=[matrix(p).clone() for p in self.mats]
        self.acc=[torch.zeros_like(w) for w in self.initial]
        self.tick=torch.zeros((),device=dev,dtype=torch.long)
        self.bias=torch.zeros((),device=dev)
        self.sums=torch.zeros(len(self.mats),len(TOTALS),device=dev,dtype=torch.float64)
        self.peaks=torch.zeros(len(self.mats),len(PEAKS),device=dev)
        self.closed=False

    @torch.no_grad()
    def step(self,closure=None):
        assert closure is None and not self.closed
        span,_,_,tol,_=self.cfg
        old=[matrix(p).clone() for p in self.mats]
        super().step()
        sign=1.-2.*((self.tick//span)%2)
        sums=[]
        peaks=[]
        for j,(w,p,geo) in enumerate(zip(old,self.mats,self.geom,strict=True)):
            value,data,peak=constrain(w,matrix(p)-w,matrix(p.grad),geo,tol)
            p.copy_(value.reshape_as(p))
            self.acc[j].add_((value-w)*sign)
            sums.append(data)
            peaks.append(peak)
        self.sums.add_(torch.stack(sums).double())
        self.peaks.copy_(torch.maximum(self.peaks,torch.stack(peaks)))
        self.bias.add_(sign)
        self.tick.add_(1)

    @torch.no_grad()
    def finish(self,nupdates):
        assert not self.closed and int(self.tick)==nupdates
        self.closed=True
        _,rank,_,tol,_=self.cfg
        assert torch.isfinite(self.sums).all() and torch.isfinite(self.peaks).all()
        new=[]
        data=[]
        motion=[]
        for j,(p,w) in enumerate(zip(self.mats,self.initial,strict=True)):
            d=matrix(p)-w
            alt=self.acc[j]-(self.bias/self.tick)*d
            a,b,r=sketch(d,alt,rank,self.priors[j],split=True)
            assert torch.isfinite(a).all() and torch.isfinite(b).all() and torch.isfinite(r).all()
            new.append((a,b))
            data.append(r.tolist()+[float(a.square().sum()),float(b.square().sum())])
            row=dict(zip(TOTALS,self.sums[j].tolist(),strict=True))
            row.update(zip(PEAKS,self.peaks[j].tolist(),strict=True))
            assert row["count"]==nupdates==sum(row[k] for k in TOTALS[1:6])
            assert max(row["length_error"],row["work_error"])<tol and row["bound_excess"]==0.
            assert row["history_reduction"]+1.e-6*row["history_at_center"]+1.e-12>=row["offset_sq"]
            motion.append(row)
        return {"full":new},dict(motion=motion,history={"full":data})
