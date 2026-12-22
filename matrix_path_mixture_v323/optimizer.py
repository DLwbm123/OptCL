"""Select a common combination of two causal iterate averages at a phase boundary."""
from pathlib import Path
import sys
import math
import torch
import numpy as np

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_row_dual_v276.optimizer import RowDual


def polygon(c):
    """Vertices of {a>=0, sum(a)<=1, c @ a<=0}, including degenerate cases."""
    v=[np.zeros(2)]
    for i in range(2):
        if c[i]<=0.:
            v.append(np.eye(2)[i])
    if c.min()<0.<c.max():
        v.append(np.abs(c[::-1])/np.abs(c).sum())
    return np.array(v)


def nearest(x,c,v):
    if np.min(x)>=0. and x.sum()<=1. and x@c<=0.:
        return x.copy()
    if len(v)==1:
        return v[0].copy()
    d=np.roll(v,-1,axis=0)-v
    z=np.divide(((x-v)*d).sum(1),(d*d).sum(1),where=(d*d).sum(1)>0.,
                out=np.zeros(len(d)))
    choices=v+np.clip(z,0.,1.)[:,None]*d
    return choices[((x-choices)**2).sum(1).argmin()]


def certify(u,c,a,t):
    """Tangent upper bound evaluated over all vertices, primal robust value."""
    v=polygon(c)
    slope=t*u[0]+(1.-t)*u[1]
    score=(u@a).min()-.5*(a@a)
    upper=slope@a-.5*(a@a)+max(0.,float(((v-a)@(slope-a)).max()))
    gap=max(0.,upper-score)
    violation=max(0.,-a.min(),a.sum()-1.,c@a)
    return float(score),float(gap),float(violation)


def maximize(u,c):
    """One dimensional convex dual of two-fold worst-case utility."""
    if not (np.isfinite(u).all() and np.isfinite(c).all()):
        raise ArithmeticError("nonfinite two-fold problem")
    v=polygon(c)
    left,right=0.,1.
    for i in range(54):
        t=left if i==0 else right if i==1 else (left+right)*.5
        a=nearest(t*u[0]+(1.-t)*u[1],c,v)
        sign=(u[0]-u[1])@a
        if (i==0 and sign>=0.) or (i==1 and sign<=0.) or sign==0.:
            break
        if sign<0.:
            left=t
        else:
            right=t
    return a,t,*certify(u,c,a,t)


def observe(s,g,w,span):
    """Only previous averages and the current total gradient enter these scores."""
    previous=s["audit"][0]
    phase=torch.floor(previous/span).remainder(2.)
    available=(previous>=span).to(w)
    folds=torch.stack([1.-phase,phase])*available
    gn=g.norm()
    q=[]
    for avg in (s["recent"],s["global"]):
        change=avg-w
        slope=-(g*change).sum()/(gn*change.norm()).clamp_min(1.e-30)
        q.append(slope.clamp(-1.,1.))
    x=torch.stack(q)
    s["vote"].add_(folds[:,None]*torch.cat([x,x.square(),x.new_ones(1)])[None,:])


def evidence(s):
    z=s["vote"].double()
    return torch.where(z[:,2:4]>0.,z[:,:2]/z[:,2:4].clamp_min(1.e-60).sqrt(),0.)


def cost(s,x):
    return (s["left"].double().T@x).square().sum()+(x@s["right"].double()).square().sum()


def parts(s,w):
    d=w.double()-s["entry"].double()
    e=s["recent"].double()-w.double()
    f=s["global"].double()-w.double()
    return torch.stack([cost(s,d),cost(s,d+e),cost(s,d+f),
                        d.square().sum(),e.square().sum()+f.square().sum()])


def candidate(s,w,a):
    raw=w.double()
    move=a[0]*(s["recent"].double()-raw)+a[1]*(s["global"].double()-raw)
    value=(raw+move).to(w)
    actual=value.double()-raw
    after=cost(s,value.double()-s["entry"].double())
    return value,torch.stack([after,actual.square().sum(),(move-actual).square().sum()])


class PathMixture(RowDual):
    @classmethod
    def for_steps(cls,steps):
        def make(params,**options):
            return cls(params,phase_steps=steps,**options)
        return make

    def __init__(self,params,lr=.1,*,phase_steps=None,path_tolerance=.0005,**options):
        if (phase_steps is not None and (type(phase_steps)!=int or phase_steps<1)
                or not 0.<path_tolerance<1.):
            raise ValueError("invalid averaging configuration")
        super().__init__(params,lr,**options)
        cfg,=self.param_groups
        cfg.update(phase_steps=phase_steps,path_tolerance=path_tolerance,tick=0)

    def load_state_dict(self,state_dict):
        super().load_state_dict(state_dict)
        cfg,=self.param_groups
        for key,p in zip(state_dict["param_groups"][0]["params"],cfg["params"],strict=True):
            for name in ("left","right"):
                if name in state_dict["state"].get(key,{}):
                    self.state[p][name]=state_dict["state"][key][name].to(p.device).clone()

    @torch.no_grad()
    def _prepare(self,p):
        s=self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim>=2 and "left" in s:
            w=p.flatten(1)
            s.update(recent=w.clone(),vote=w.new_zeros((2,5)))
            s["global"]=w.clone()

    def _kernel(self,active):
        for p,cfg in active:
            s=self.state[p]
            if "vote" in s:
                observe(s,p.grad.flatten(1),p.flatten(1),cfg["span"])
        super()._kernel(active)
        for p,cfg in active:
            s=self.state[p]
            if "vote" in s:
                count=s["audit"][0]
                s["global"].lerp_(p.flatten(1),count.reciprocal())
                s["recent"].lerp_(p.flatten(1),count.clamp_max(cfg["span"]).reciprocal())

    @torch.no_grad()
    def _adjust(self):
        self.invalidate()
        cfg,=self.param_groups
        if "endpoint" in cfg:
            raise RuntimeError("endpoint already adjusted")
        selected=[p for p in cfg["params"] if "vote" in self.state.get(p,{})]
        if selected:
            usable=torch.stack([self.state[p]["vote"][:,4].min()>0. for p in selected])
            selected=[p for p,ok in zip(selected,usable.tolist(),strict=True) if ok]
        blocks=[(self.state[p],p.flatten(1)) for p in selected]
        record={"blocks":len(blocks)}
        if blocks:
            u=torch.stack([evidence(s) for s,w in blocks]).mean(0).cpu().numpy()
            stats=torch.stack([parts(s,w) for s,w in blocks]).sum(0).cpu().numpy()
            old=stats[:3]
            budget=max(1.e-60,float(old.sum()))
            c=(old[1:]-old[0])/budget
            a,t,score,gap,violation=maximize(u,c)
            values,metrics=zip(*(candidate(s,w,a) for s,w in blocks),strict=True)
            after,size,write=torch.stack(metrics).sum(0).tolist()
            scale=max(1.e-60,float(stats[3]))
            radius=math.sqrt(2.*gap*stats[4]/scale)+math.sqrt(write/scale)
            excess=max(0.,after-old[0])/budget
            accept=(radius<=cfg["path_tolerance"] and violation<=1.e-10 and
                    excess<=cfg["path_tolerance"] and score>=-1.e-10)
            record.update(first_recent=u[0,0],first_full=u[0,1],
                          second_recent=u[1,0],second_full=u[1,1],
                          cost_base=old[0],cost_recent=old[1],cost_full=old[2],
                          cost_candidate=after,recent=a[0],full=a[1],dual=t,score=score,
                          gap=gap,violation=violation,bound=radius,excess=excess,
                          ratio=math.sqrt(size/scale),accepted=int(accept),
                          moments_bytes=sum(s["recent"].nbytes+s["global"].nbytes+
                                            s["vote"].nbytes for s,w in blocks))
            if not all(map(math.isfinite,record.values())):
                raise ArithmeticError("nonfinite boundary record")
            if accept:
                for p,(s,w),value in zip(selected,blocks,values,strict=True):
                    s["contrast"].add_((s["balance"]/s["audit"][0])*(value-w))
                    p.copy_(value.reshape_as(p))
        cfg["endpoint"]=record

    @torch.no_grad()
    def step(self,closure=None,*,graph=False):
        cfg,=self.param_groups
        if "endpoint" in cfg:
            raise RuntimeError("finish the current phase first")
        super().step(closure,graph=graph)
        cfg["tick"]+=1
        if cfg["phase_steps"]==cfg["tick"]:
            self._adjust()

    @torch.no_grad()
    def finish_task(self):
        cfg,=self.param_groups
        if cfg["phase_steps"] is not None and cfg["phase_steps"]!=cfg["tick"]:
            raise ValueError("phase ended before its declared boundary")
        if "endpoint" not in cfg:
            self._adjust()
        out=super().finish_task()
        out.update(mixture=cfg.pop("endpoint"),endpoint_clock=cfg["tick"],
                   before_readout=cfg["phase_steps"] is not None)
        cfg["tick"]=0
        return out
