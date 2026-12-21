"""Choose positive split support before imposing the rank constraint."""
from pathlib import Path
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_split_v230.optimizer import merge


def directions(d,r,k):
    """Positive-part eigensystem of dd' - rr', with a short QR core when helpful."""
    m,n=d.shape
    if m>2*n:
        basis,thin=torch.linalg.qr(torch.cat((d,r),dim=1),mode="reduced")
        a,b=thin.split(n,dim=1)
    else:
        basis=None
        a,b=d,r
    gram=a@a.T-b@b.T
    l,u=torch.linalg.eigh((gram+gram.T)*.5)
    s=l[-k:].clamp_min(0.)
    top=u[:,-k:]
    if basis is not None:
        top=basis@top
    x=top*s.sqrt()
    residual=(d@(d.T@x)-r@(r.T@x)-x*s).norm()
    discarded=l[:-k].clamp_min(0.)
    error=discarded.square().sum()+l.clamp_max(0.).square().sum()
    stats=torch.stack([s.sum(),l.clamp_min(0.).sum(),l.clamp_max(0.).abs().sum(),
                       s.square().sum(),error,residual])
    return x,stats


def update(d,r,rank,old_left=None,old_right=None):
    k=min(rank,max(1,min(d.shape)//4))
    d,r=d.double(),r.double()
    den=(d.square().sum()+r.square().sum()).clamp_min(1.e-30).sqrt()
    x,y=d/den,r/den
    l,u=directions(x,y,k)
    h,v=directions(x.T,y.T,k)
    return merge(old_left,l,k),merge(old_right,h,k),u,v


class PositiveMetric(AdaptiveMetric):
    fields_positive=("selected","positive","negative","captured_sq","error_sq","residual")

    def __init__(self,params,lr=.1,*,positive=True,**kwargs):
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            if not cfg["split"]:
                raise ValueError("split displacement is required")
            cfg.update(positive=positive)

    @torch.no_grad()
    def finish_task(self):
        # Keep an audit of the original order of screening in the very same state.
        blocks=[]
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s=self.state[p]
                if p.ndim<2 or "audit" not in s:
                    continue
                if not cfg["positive"]:
                    blocks.append(None)
                    continue
                d=p.flatten(1)-s["entry"]
                r=s["contrast"]-(float(s["balance"])/float(s["audit"][0]))*d
                blocks.append((p,update(d,r,cfg["rank"],s.get("left"),s.get("right"))))
        data=super().finish_task()
        out=[]
        for j,item in enumerate(blocks):
            if item is None:
                continue
            p,(left,right,u,v)=item
            s=self.state[p]
            old=data["prior_stats"][j]
            out.append([j,*old[4:6],*u.tolist(),*v.tolist()])
            s.update(left=left,right=right)
            old[4:6]=[float(u[0]),float(v[0])]
            old[-2:]=[float(left.square().sum()),float(right.square().sum())]
            inc=.5*sum(old[4:6])
            start=data["masses"][j][0]
            data["masses"][j]=[start,inc,start+inc]
            s["cumulative"]=start+inc
        labels=["index","base_left","base_right"]+[s+k for s in ("left_","right_")
                                                   for k in self.fields_positive]
        data.update(signed=out,signed_fields=labels)
        return data
