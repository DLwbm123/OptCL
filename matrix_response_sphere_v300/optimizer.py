"""Regulate a joint matrix-vector response without changing total work and length."""
import math
from pathlib import Path
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_joint_direction_v299.optimizer import record


def unit(x):
    return x/x.norm().clamp_min(1.e-28)


def dot(x,y):
    return (x*y).sum()


def project(x,v):
    a=x@v
    return (a-a.mean())[:,None]*v[None,:]


def sphere(g,d,v):
    """Attain the minimum projected norm, then choose a closest minimizer."""
    v=unit(v.double())
    g,d=g.double(),d.double()
    n=unit(g)
    a=project(n,v)
    b=n-a
    p,q=a.norm(),b.norm()
    size=d.norm()
    work=dot(n,d)
    req=work.abs()
    rest=((size-req).clamp_min(0.)*(size+req)).sqrt()
    target=(p*req-q*rest).clamp_min(0.)
    other=(q*req+p*rest)
    boundary=work.sign()*(target*unit(a)+other*unit(b))
    direct=work/q.clamp_min(1.e-28)
    reach=((size-direct.abs()).clamp_min(0.)*(size+direct.abs())).sqrt()
    free=d-project(d,v)
    free=free-dot(free,unit(b))*unit(b)
    free=free-project(free,v)
    free=free-dot(free,unit(b))*unit(b)
    inner=direct*unit(b)+reach*unit(free)
    active=req>size*q
    answer=torch.where(active,boundary,inner)
    valid=((q>1.e-9) & (g.norm()>1.e-22) & (size>1.e-22) &
           (v.norm()>.99999) & ((active & (p>1.e-9)) | (~active &
           ((free.norm()>1.e-9*size) | (reach<1.e-10*size)))))
    return torch.where(valid,answer,d),valid,active,target


def pairing(cfg):
    shapes={}
    for p in cfg["params"]:
        if p.ndim<1:
            continue
        key=(p.size(0),p.device,p.dtype)
        rows=shapes.setdefault(key,([],[]))
        rows[int(p.ndim==1)].append(p)
    return [(m[0],v[0]) for m,v in shapes.values() if len(m)==len(v)==1
            and m[0].size(0)>=3 and m[0].numel()>=2*m[0].size(0)]


def join(w,b):
    return torch.cat((w,b[:,None]),dim=1)


def written(w,b,g,bg,step,vector,v,tol):
    """Use the two original rounded steps for the equality constraints."""
    entry=join(w,b)
    grad=join(g,bg)
    x=join((w+step)-w,vector-b)
    size=x.double().norm().clamp_min(1.e-25)
    cand,ok,edge,lower=sphere(grad,x,v)
    real=(entry+cand.to(entry))-entry
    delta=real.double()-x.double()
    n=unit(grad.double())
    axis=unit(v.double())
    before=project(x.double(),axis).norm()/size
    after=project(real.double(),axis).norm()/size
    length=(real.double().norm()/size-1.).abs()
    work=dot(n,delta).abs()/size
    up=dot(n,real.double()).clamp_min(0.)/size
    err=(after-lower/size).abs()
    peaks=torch.stack([length,work,up,err])
    safe=ok & torch.isfinite(peaks).all() & (peaks.max()<=tol)
    outcome=torch.where(safe,real,x).double()
    stats=torch.stack([torch.ones_like(err),ok,safe,safe&edge,before,torch.where(safe,after,before),
                       torch.where(safe,delta.norm()/size,0.),x[:,-1].double().square().sum(),
                       outcome[:,-1].square().sum(),size.square(),
                       -dot(grad.double(),x.double()),-dot(grad.double(),outcome)])
    return (torch.where(safe,cand[:,:-1].to(w),step),
            torch.where(safe,b+cand[:,-1].to(b),vector),
            torch.cat([stats,torch.where(safe,peaks,0.)]).to(w))


class ResponseSphere(AdaptiveMetric):
    fields=("steps","valid","accepted","positive","before","after","change","old_vector_sq",
            "new_vector_sq","step_sq","old_work","new_work","peak_length","peak_work",
            "peak_up","peak_solution")

    def __init__(self,params,lr=.1,*,steer=True,match_tol=.0005,**kwargs):
        if type(steer) is not bool or not 0.<match_tol<1.:
            raise ValueError("invalid response projection settings")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(steer=steer,match_tol=match_tol)

    @torch.no_grad()
    def _prepare(self,p):
        s=self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim<2:
            return
        cfg=next(c for c in self.param_groups if any(q is p for q in c["params"]))
        if cfg["steer"] and any(m is p for m,_ in pairing(cfg)) and float(s["scale"])>.5:
            n=s["entry"].size(1)+1
            s.update(joint=p.new_zeros(2,n),weight=p.new_zeros(2),energy_joint=p.new_zeros(2),
                     signals=p.new_zeros(5),estimate=p.new_zeros(2,n))
            if "axis" in s:
                s["sphere"]=p.new_zeros(len(self.fields))

    def _kernel(self,active):
        live={p for p,_ in active}
        used=set()
        self._pairs={}
        for cfg in self.param_groups:
            if not cfg["steer"]:
                continue
            for p,v in pairing(cfg):
                if p in live and v in live and "joint" in self.state[p]:
                    s=self.state[p]
                    self._pairs[id(s)]=v
                    if "axis" in s:
                        used.add(v)
        try:
            super()._kernel([(p,cfg) for p,cfg in active if p not in used])
        finally:
            self._pairs=None

    def _local(self,w,g,h,radius,s,cfg):
        p,d,cost=super()._local(w,g,h,radius,s,cfg)
        b=self._pairs.get(id(s))
        if b is None:
            return p,d,cost
        grad=b.grad
        opinions,_=record(s,join(g,grad),grad)
        s["estimate"].copy_(opinions)
        mass=g.square().sum()
        s["signals"].add_(torch.stack([torch.ones_like(mass),g.sum(0).square().sum(),mass,
                                       grad.sum().square(),grad.square().sum()]))
        if "axis" not in s:
            return p,d,cost
        v=self.state[b]
        factor=cfg["vector_factor"] if v.get("previous",False) else 1.
        vector=torch.add(b,grad*v["scale"],alpha=-.6823278038280193*cfg["lr"]*factor)
        move,value,stats=written(w,b,g,grad,d,vector,s["axis"],cfg["match_tol"])
        b.copy_(value)
        v["audit"][0].add_(1.)
        buf=s["sphere"]
        buf[:12].add_(stats[:12])
        buf[12:].copy_(torch.maximum(buf[12:],stats[12:]))
        return p,move,cost

    @torch.no_grad()
    def finish_task(self):
        keep,seen,records=[],[],[]
        idx=-1
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s=self.state[p]
                if "audit" not in s or p.ndim<2:
                    continue
                idx+=1
                if "joint" not in s:
                    continue
                steps,a,b,c,d=s["signals"].tolist()
                pair=s["estimate"].double()
                l,r=pair.unbind()
                confidence=float(l@r)
                axis=unit(l+r)
                sim=float(axis@s["axis"].double()) if "axis" in s else 0.
                good=(steps>=4 and b>0. and d>0. and a<=cfg["threshold"]*b and
                      c<=cfg["threshold"]*d and confidence>0.)
                seen.append([idx,steps,a,b,c,d,float(l.norm()),float(r.norm()),confidence,
                             float(axis[-1]),sim,int(good)])
                if good:
                    keep.append((p,axis.to(p)))
                if "sphere" in s:
                    records.append([idx,*s["sphere"].tolist()])
        info=super().finish_task()
        extra=0
        for p,axis in keep:
            self.state[p]["axis"]=axis
            extra+=axis.nbytes
        info.update(joint_signal=seen,signal_fields=["index","steps","matrix_sum","matrix_mass",
                    "vector_sum","vector_mass","first","second","agreement","last_coordinate",
                    "previous_alignment","pass"],sphere=records,sphere_fields=["index",*self.fields],
                    joint_bytes=extra)
        info["history_bytes"]+=extra
        return info
