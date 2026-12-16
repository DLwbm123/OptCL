"""An affine constraint on the cross terms of a path. All calculations are per matrix."""
import torch
from inside import tr,prod,energy,pieces,parts,reject,tangential


def attach(bank,previous=None):
    """Two scalar sums of squared actual responses for each matrix and exit."""
    bank.sums=[]
    for i,y in enumerate(bank.left):
        u=y[0]
        blank=u.new_zeros((1,u.shape[1],1,2))
        z=blank if previous is None else torch.cat([previous.sums[i],blank],dim=0)
        assert z.shape[0]==bank.tasks and torch.isfinite(z).all() and (z>=0).all()
        bank.sums.append(z)
        bank.nbytes+=z.numel()*z.element_size()
    return bank


def add_actual(delta,l,v,sums):
    a,b=pieces(delta,l,v)
    sums.add_(torch.cat([energy(a),energy(b)],-1))


def direction(origin,move,spent):
    """Signed distance to the hyperplane of zero cumulative cross term."""
    ss=energy(origin)
    inv=torch.where(ss>1e-30,ss.clamp_min(1e-30).rsqrt(),0.)
    margin=(.5*(ss-spent)+prod(origin,move))*inv
    return origin*inv,margin


def error(left,right):
    return (left.relu().square()+right.relu().square()).mean(0)


def solve(x,g,c,l,f,v,d,sums,cap,length_only):
    h,a,b=parts(x,l,f,v,d)
    nl,sl=direction(h,a,sums[...,:1])
    nr,sr=direction(d,b,sums[...,1:])
    u,t=nl*sl.relu(),nr*sr.relu()
    normal=(t@tr(v)+l@reject(u,v)).mean(0)
    correction=-tangential(normal,g,c)
    xx=energy(x)
    length=xx.clamp_min(1e-24).sqrt()
    # Minimizer of the quadratic majorant with a unit proximal cost and a radius cap.
    radius=cap*xx.sqrt()
    factor=radius/energy(correction).sqrt().clamp_min(1e-30)
    z=correction*factor.clamp_max(.5)
    trial=x+z
    scale=energy(trial).sqrt()/length
    za,zb=pieces(z,l,v)
    before=error(sl,sr)
    after=error(sl+prod(nl,za),sr+prod(nr,zb))
    if length_only:
        actual=x*scale
        applied=error(sl+prod(nl,a)*(scale-1),sr+prod(nr,b)*(scale-1))
    else:
        actual=trial
        applied=after
    n=energy(z)
    check=[xx,n,before,after,applied,energy(actual),-prod(g,x),-prod(g,actual),(n>1e-8*xx).float(),
           (3*n+after-before).relu()/(xx+before).clamp_min(1e-24),
           prod(z,g).abs()/(length*energy(g).sqrt()).clamp_min(1e-22),energy(z@c).sqrt()/length,
           (energy(trial).sqrt()-energy(actual).sqrt()).abs()/length]
    health=[(sl>0).float().mean(0),(sr>0).float().mean(0),(factor<.5).float(),
            (prod(h,a)<0).float().mean(0),(prod(d,b)<0).float().mean(0)]
    return actual,torch.cat(check,-1),torch.cat(health,-1)


def snapshot(l,f,v,d,sums):
    h=f-(tr(l)@d)@tr(v)
    squared=torch.cat([energy(h),energy(d)],-1)
    def values(x):
        return x.squeeze(-2).sum(1).tolist()
    return dict(displacement=values(squared),path=values(sums),
                coherent=values((squared>sums).float()),count=l.shape[1])
