"""Protect pairwise row differences along reliable parameter directions.
The inner iteration only needs a matrix of right-factor coordinates and a scalar.
"""
from pathlib import Path
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_row_expansion_v286.optimizer import ExpansionMetric,centered
from matrix_split_v230.optimizer import solve


def pairwise(products):
    return products.diagonal().unsqueeze(0)-products


def geometry(entry,left,right,penalty):
    """One decomposition per task. Zero factors yield zero margin operators."""
    u,s,_=torch.linalg.svd(left.double(),full_matrices=False)
    z,t,_=torch.linalg.svd(right.double(),full_matrices=False)
    l=(penalty*s.square())[:,None]
    rr=(penalty*t.square())[None,:]
    r=(1.+rr).reciprocal()
    h=(1.+l).reciprocal()
    both=(1.+l+rr).reciprocal()
    inverse=(u,z,h-1.,r-1.,both+1.-h-r)
    raw=centered(entry.double())@z
    scores=raw*t.square()
    e=(r*scores.square()).sum(1)
    scale=(e.numel()*e.max()+e.sum()).sqrt().clamp_min(1.e-24)
    v=scores/scale
    mask=pairwise(raw@v.T)>0.
    return inverse,v,mask,r,both-r,l,rr


def margins(y,v,mask):
    return pairwise(y@v.T)*mask


def adjoint(h,v,mask):
    a=h*mask
    return a.sum(0)[:,None]*v-a@v


def optimize(w,g,target,info,strength,retain,steps,tol):
    inverse,v,mask,r,delta,l,rr=info
    u,z=inverse[:2]
    def norm2(x):
        return x.square().sum()+((u.T@x).square()*l).sum()+((x@z).square()*rr).sum()
    gg=g.double()
    gn=gg.norm()
    n=gg/gn.clamp_min(1.e-30)
    normal=solve(n,inverse)
    den=(normal*n).sum().clamp_min(1.e-30)
    d=target.double()
    d=d-n*(d*n).sum().clamp_min(0.)
    base=(d*n).sum().clamp_max(0.)
    size=norm2(d).sqrt().clamp_min(1.e-25)
    dn,nn,nz=d@z,normal@z,n@z
    rate=2./(2.+strength)
    def move(y,a):
        loss=(-margins(dn+y+a*nn,v,mask)).clamp_min(0.)
        grad=adjoint(loss,v,mask)
        update=grad*r+u@((u.T@grad)*delta)
        b=(1.-rate)*y+rate*strength*update
        t=(1.-rate)*a
        t=t-((1.-retain)*base+(b*nz).sum()+t*den).clamp_min(0.)/den
        return b,t
    y,a=torch.zeros_like(dn),torch.zeros_like(base)
    for _ in range(steps):
        y,a=move(y,a)
    p,c=move(y,a)
    x=d+y@z.T+a*normal
    gap=norm2((p-y)@z.T+(c-a)*normal).sqrt()/rate
    written=(w+x.to(w))-w
    bound=(gap+norm2(written.double()-x).sqrt())/size
    ok=torch.isfinite(x).all() & (bound<=tol)
    step=torch.where(ok,x.to(w),target)
    actual=((w+step)-w).double()
    old=(-margins(dn,v,mask)).clamp_min(0.).square().sum()
    new=(-margins(actual@z,v,mask)).clamp_min(0.).square().sum()
    distance=norm2(actual-d)
    work=(actual*n).sum()
    excess=(distance+strength*(new-old)).clamp_min(0.)/size.square()
    violation=(work-retain*base).clamp_min(0.)/size
    row=torch.stack([torch.ones_like(old),ok,old>size.square()*1.e-14,old,new,
                     distance,norm2(d),norm2(actual),-base*gn,-work*gn,
                     torch.where(ok,bound,0.),violation,torch.where(ok,excess,0.)])
    return step,row.to(w)


class ContrastMetric(ExpansionMetric):
    """Reuse only the phase eligibility and statistics from the expansion study."""
    names_expand=("count","accepted","active","before","after","change","old_sq",
                  "new_sq","old_work","new_work","peak_error","peak_violation","peak_excess")

    def __init__(self,params,lr=.1,*,retain=.8,**kwargs):
        if not 0.<=retain<=1.:
            raise ValueError("bad progress floor")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(retain=retain)

    def load_state_dict(self,state_dict):
        super().load_state_dict(state_dict)
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s=self.state[p]
                for key in ("left","right"):
                    if key in s:
                        s[key]=s[key].float()
                if "record" in s:
                    s["geometry"]=geometry(s["entry"],s["left"],s["right"],cfg["penalty"])

    @torch.no_grad()
    def _prepare(self,p):
        s=self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if "record" in s:
            cfg=next(c for c in self.param_groups if any(q is p for q in c["params"]))
            s["geometry"]=geometry(s["entry"],s["left"],s["right"],cfg["penalty"])

    def _local(self,w,g,h,radius,s,cfg):
        if "record" not in s:
            return super()._local(w,g,h,radius,s,cfg)
        p,d,cost=AdaptiveMetric._local(self,w,g,h,radius,s,cfg)
        step,line=optimize(w,g,d,s["geometry"],cfg["stiffness"],cfg["retain"],
                           cfg["steps_inner"],cfg["inner_tolerance"])
        t=s["record"]
        t[:10].add_(line[:10])
        t[10:].copy_(torch.maximum(t[10:],line[10:]))
        return p,step,cost

    @torch.no_grad()
    def finish_task(self):
        extra=[]
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s=self.state[p]
                if "geometry" not in s:
                    continue
                inv,v,mask,*_=s["geometry"]
                initial=margins(s["entry"].double()@inv[1],v,mask)
                final=margins(p.flatten(1).double()@inv[1],v,mask)
                extra.append([int(mask.sum()),int(((final<=0.)&mask).sum()),
                              initial.sum().item(),final.sum().item(),
                              (initial-final).clamp_min(0.).square().sum().item()])
        info=super().finish_task()
        info["pair_fields"]=info.pop("expand_fields")+["pairs","lost","start_sum","end_sum","damage"]
        info["pairs"]=[[*line,*a] for line,a in zip(info.pop("expansion"),extra,strict=True)]
        return info
