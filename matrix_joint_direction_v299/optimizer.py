"""Estimate and constrain a common row step from same-iteration gradient products."""
import math
from pathlib import Path
import sys
import torch

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_row_dual_v276.optimizer import RowDual, insensitive


def record(s,g,b):
    """Cross moment in an augmented right Gram. No single observation is retained."""
    scale = (g.norm()*b.norm()).clamp_min(1.e-25)
    obs = (b @ g) / scale
    i = s["audit"][0].remainder(2.)
    mask = torch.stack([1.-i,i])
    s["joint"].add_(mask[:,None]*obs[None,:])
    s["weight"].add_(mask*obs.norm())
    s["energy_joint"].add_(mask*obs.square().sum())
    # Agreement of gradient products across distinct steps in each subsequence.
    v = s["joint"].double()
    e = s["energy_joint"].double()
    support = s["weight"].double().square() - e
    num = v.square().sum(1)-e
    corr = torch.where(support>1.e-6*e, (num/support.clamp_min(1.e-30)).clamp(0.,1.), 0.)
    conf = corr.sqrt()
    direction = v/v.norm(dim=1,keepdim=True).clamp_min(1.e-25)
    return direction*conf[:,None],conf


def robust(pair,normal):
    """Maximize the minimum of two linear models with a common squared penalty."""
    n = normal.double()
    n = n / n.norm().clamp_min(1.e-28)
    a,b = (pair - ((pair@n)[:,None]*n[None,:])).unbind()
    d = a-b
    t = (-(b*d).sum()/d.square().sum().clamp_min(1.e-30)).clamp(0.,1.)
    y = b+t*d
    x = y-(y*n).sum()*n
    primal = torch.minimum((a*x).sum(),(b*x).sum())-.5*x.square().sum()
    gap = (.5*y.square().sum()-primal).clamp_min(0.)
    return x, t, (2.*gap+1.e-14).sqrt()


def coupled(w,g,d,pair,factor,tol):
    """Do not change the centered displacement or the current first-order work."""
    m,n = g.shape
    q = math.sqrt(m)
    a = g.double().sum(0)/q
    v,t,bound = robust(pair,a)
    u = (w+d).double()
    radius = (u-u.mean(0,keepdim=True)).norm()/math.sqrt(min(m-1,n))
    scale = radius*factor.double()
    correction = scale*(v/q)
    new = d + correction.to(d)[None,:]
    actual = (w+new)-w
    delta = actual.double()-((w+d)-w).double()
    rel = ((d.norm().double()+scale.abs()).clamp_min(1.e-20))
    size = delta.norm()/rel
    out_error = (delta-correction[None,:]).norm()/rel+bound*scale.abs()/rel
    gu = g.double()/g.double().norm().clamp_min(1.e-25)
    mean = delta.mean(0,keepdim=True)
    residual = (delta-mean).norm()/rel
    work = (gu*delta).sum().abs()/rel
    up = (gu*actual.double()).sum().clamp_min(0.)/rel
    over = (delta.norm()-scale.abs()).clamp_min(0.)/rel
    ok = (torch.isfinite(out_error) & (bound<=tol) & (out_error<=tol) &
          (residual<=tol) & (work<=tol) & (up<=tol) & (over<=tol))
    stats = torch.stack([torch.ones_like(radius),ok,ok & (size>1.e-6),scale.abs(),
                         v.norm(),t,size*ok,delta.norm()*ok,
                         bound,out_error,residual,work,up,over])
    return torch.where(ok,new,d),stats.to(w)


class JointDirection(RowDual):
    gauge_fields=("count","accepted","changed","scale","support","mix","relative",
                  "moved","confidence_left","confidence_right","aligned","pair_gate",
                  "peak_bound","peak_write","peak_center","peak_work","peak_up","peak_radius")

    def __init__(self,params,lr=.1,*,orientation=1,split_tol=.0005,**kwargs):
        if orientation not in (-1,0,1) or not 0.<split_tol<1.:
            raise ValueError("invalid common step settings")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(orientation=orientation,split_tol=split_tol)

    @torch.no_grad()
    def _prepare(self,p):
        s=self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if "total" not in s:
            return
        cfg=next(c for c in self.param_groups if any(q is p for q in c["params"]))
        matches=[q for q in cfg["params"] if q.ndim==1 and q.numel()==p.size(0)
                 and q.device==p.device and q.dtype==p.dtype]
        if cfg["orientation"] and len(matches)==1:
            s.update(joint=p.new_zeros(2,s["total"].size(1)),weight=p.new_zeros(2),
                     energy_joint=p.new_zeros(2),v_common=p.new_zeros(()),
                     v_energy=p.new_zeros(()),gauge=p.new_zeros(len(self.gauge_fields)))

    def _kernel(self,active):
        # Match by size within a parameter group. A missing gradient disables that step.
        self._vectors={(id(cfg),p.numel(),p.device,p.dtype):p.grad for p,cfg in active
                       if p.ndim==1}
        try:
            super()._kernel(active)
        finally:
            self._vectors=None

    def _local(self,w,g,h,radius,s,cfg):
        p,d,cost=super()._local(w,g,h,radius,s,cfg)
        if "joint" not in s:
            return p,d,cost
        b=self._vectors.get((id(cfg),w.size(0),w.device,w.dtype))
        if b is None:
            return p,d,cost
        gamma=1.-cfg["window"]
        s["v_common"].lerp_(b.sum().square(),gamma)
        s["v_energy"].lerp_(b.square().sum(),gamma)
        av=insensitive(s["v_common"],s["v_energy"],cfg["threshold"])
        ag=insensitive(s["combined"],s["mass"],cfg["threshold"])
        mix,conf=record(s,g,b)
        agree=(mix[0]*mix[1]).sum()
        scale=cfg["weight"]*ag*av*(2.*s["scale"]-1.).square()*(agree>0.)
        rate=min(1.,cfg["tracking"]*cfg["lr"]/cfg["base"])
        step,stats=coupled(w,g,d,mix,scale*(cfg["orientation"]*rate),cfg["split_tol"])
        buf=s["gauge"]
        buf[:8].add_(stats[:8])
        buf[8:10].add_(conf.to(w))
        buf[10].add_(agree.to(w))
        buf[11].add_(scale)
        buf[12:].copy_(torch.maximum(buf[12:],stats[8:]))
        return p,step,cost

    @torch.no_grad()
    def finish_task(self):
        rows=[]
        i=-1
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s=self.state[p]
                if "audit" not in s or p.ndim<2:
                    continue
                i+=1
                if "gauge" in s:
                    w=p.flatten(1)
                    c=math.sqrt(w.size(0))*w.mean(0).norm()
                    f=(w-w.mean(0)).norm()
                    rows.append([i,float(c),float(f),*s["gauge"].tolist()])
        info=super().finish_task()
        info.update(gauge=rows,gauge_fields=["index","common","centered",*self.gauge_fields])
        return info
