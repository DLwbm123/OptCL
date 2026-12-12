"""Block updates on the sphere with fixed action on remembered tangents."""
import torch


def project(y,past):
    if past is None:
        return y
    return y-(y@past.T)@past


def remember(direction,previous):
    # Each row is a complete gradient for a single stage within one model block.
    g=direction.double()
    g=g/g.norm().clamp_min(1.e-30)
    if previous is not None:
        for _ in range(2):
            g=project(g,previous)
    if float(g.norm())<1.e-9:
        return previous
    row=(g/g.norm())[None]
    return row if previous is None else torch.cat((previous,row))


def steer(d,a,target,past,mirror=False):
    assert 0.<=a<=1.
    if a<=1.e-10:
        return None
    g=target.double()
    e=project(d,past)
    h=project(g,past)
    norm=e.norm()
    scale=h.norm()
    r=a*norm
    if norm<=1.e-9*d.norm() or scale<=1.e-9*g.norm():
        return None
    u=e/norm
    v=h/scale
    z=u+a*v
    size=z.norm()
    if float(size)<1.e-9:
        return None
    unit=z/size
    cosine=unit@u
    if mirror:
        unit=2*cosine*u-unit
    delta=r*(unit-u)
    y=d*a
    x=y+delta
    lin=g@delta
    length=delta.square().sum()
    implied=(1.+size)*scale*length/(2*a*r)
    leak=(past@delta).norm() if past is not None else r.new_zeros(())
    ref=y.norm()
    gap=(lin-implied).abs()/(g.norm()*ref).clamp_min(1.e-20)
    logs=torch.stack((ref,x.norm(),leak,lin,implied,gap,cosine,(1.-a*a)**.5+cosine*0,
                      length.sqrt(),g.norm(),g@y))
    return x,logs


def summary(logs):
    if not logs:
        return dict(count=0)
    rows=torch.stack(logs)
    ref,actual,old,lin,implied,gap,cos,bound,move,gsize,base=rows.T
    denom=ref.norm().clamp_min(1.e-30)
    vals=torch.stack(((ref-actual).abs().max()/denom,old.norm()/denom,lin.sum(),
                      implied.sum(),gap.max(),(cos-bound).min(),move.norm()/denom,
                      base.sum(),cos.min(),gsize.norm(),denom))
    assert torch.isfinite(vals).all()
    names=("norm","leak","predicted","implied","identity","slack","change",
           "baseline","cosine","slope_norm","radius")
    return dict(count=len(rows),**dict(zip(names,vals.tolist())))
