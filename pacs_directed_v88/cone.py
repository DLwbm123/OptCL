"""Price the minimum score correction that would remove adverse margin movement."""
import torch
from pacs_realized_v83.realized import Exact,contrast,objective


def correction(d,y):
    """Euclidean projection onto the set of nondecreasing true-class margins."""
    own=d.gather(1,y[:,None])
    rivals=d.scatter(1,y[:,None],-torch.inf).sort(1,descending=True).values[:,:-1]
    k=torch.arange(2,d.size(1)+1,device=d.device,dtype=d.dtype)
    threshold=torch.maximum(own,((rivals.cumsum(1)+own)/k).amax(1,keepdim=True))
    projection=torch.minimum(d,threshold).scatter(1,y[:,None],threshold)
    return projection-d


def check(d,y):
    gap=(d.amax(1)-d.gather(1,y[:,None]).flatten()).clamp_min(0.)
    e=correction(d,y)
    c=e.square().sum(1)
    k=d.shape[1]
    assert torch.isfinite(c).all()
    assert (c+1.e-9>=.5*gap.square()).all()
    assert (c<=(1.-1./k)*gap.square()+1.e-9).all()
    assert (c<=d.square().sum(1)+1.e-9).all()
    return dict(energy=float(c.sum()),unchanged=float((gap==0).double().mean()),
                root_mean_sq=float(gap.square().mean().sqrt()))


class Directed(Exact):
    def __init__(self,mode):
        super().__init__("path")
        assert mode in ("directed","scaled")
        self.mode=mode

    def pricing(self,ctl,full,target):
        y=ctl.pair[1]
        v=contrast((full-ctl.x)@ctl.w0)
        reference=float(v.square().sum())
        audit=check(v,y)
        factor=audit["energy"]/reference if reference>0. else 1.
        assert factor<=1.+1.e-8

        def price(x):
            f,h,b=objective(x,target,ctl.w0,ctl.x,ctl.history)
            if self.mode=="directed":
                h=float(correction(contrast((x-ctl.x)@ctl.w0),y).square().sum())
            else:
                h=h*factor
            return f,h,b
        return price,reference,dict(endpoint=audit,ratio=factor)
