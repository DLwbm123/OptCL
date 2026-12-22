"""A constrained optimizer step on net displacement when the current phase ends."""
import math
import sys
from pathlib import Path
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_split_v230.optimizer import sketch
from matrix_epigraph_v312.optimizer import spectrum,reassemble


def op(x,lr):
    a,b=lr
    return a@(a.T@x)+(x@b)@b.T


def energy(x,lr):
    a,b=lr
    return (a.T@x).square().sum()+(x@b).square().sum()


def weights(z,u,v):
    """Squared norms on each block, including both orthogonal complements."""
    a,b=u.T@z,z@v
    middle=(a@v).square()
    x=a.square().sum(1)-middle.sum(1)
    y=b.square().sum(0)-middle.sum(0)
    rest=z.square().sum()-middle.sum()-x.sum()-y.sum()
    top=torch.cat((middle,x[:,None]),1)
    bot=torch.cat((y,rest[None]))
    return torch.cat((top,bot[None]),0).clamp_min(0.)


def trust(d,old,new,lam,radius,rounds=48):
    """Positive quadratic plus Frobenius ball, solved by a single multiplier."""
    zero=d.new_zeros(())
    if radius<=0. or not lam:
        return torch.zeros_like(d),zero
    u,l=spectrum(torch.cat([old[0],new[0]],dim=1))
    v,r=spectrum(torch.cat([old[1],new[1]],dim=1))
    k=1.+lam*(l[:,None]+r[None,:])
    z=-lam*op(d,old)
    w=weights(z,u,v)
    rhs=radius.square()
    lo=zero
    hi=w.sum().sqrt()/radius
    free=(w/k.square()).sum()<=rhs
    for _ in range(rounds):
        mu=(hi+lo)*.5
        inside=(w/(k+mu).square()).sum()<=rhs
        lo,hi=torch.where(inside,lo,mu),torch.where(inside,mu,hi)
    mu=torch.where(free,zero,hi)
    return reassemble(z,u,v,(k+mu).reciprocal()),mu


def radius_for(d,h):
    # The inverse squared radius adds the two inverse squared lengths.
    a,b=d.norm(),h.norm()
    return a*b/torch.hypot(a,b).clamp_min(1.e-60)


def assess(d,x,old,new,lam,radius,mu,precast=None):
    """Reproject only for a posteriori verification. x includes master rounding."""
    norm=x.norm()
    proposal=x if precast is None else precast
    y=proposal*(radius/proposal.norm().clamp_min(1.e-60)).clamp_max(1.)
    e=(1.+mu)*y+lam*(op(d+y,old)+op(y,new))
    slack=(radius.square()-y.square().sum()).clamp_min(0.)
    res=e.norm()
    gap=(res+torch.hypot(res,((2.+mu)*mu*slack).sqrt()))/(2.+mu)
    dist=(x-y).norm()
    bound=torch.where(radius>0.,gap+dist,norm)
    before=lam*energy(d,old)
    previous=lam*energy(d+x,old)
    recent=lam*energy(x,new)
    total=previous+recent+norm.square()
    unit=d.norm().clamp_min(1.e-30)
    return bound/unit,(norm-radius).clamp_min(0.)/unit,(total-before).clamp_min(0.)/unit.square(),before,previous,recent,total


class SegmentMetric(AdaptiveMetric):
    fields=("m","n","scale","length","contrast","radius","mu","bound","excess","increase",
            "old_at_start","old_at_end","new_at_end","cost","accepted","moved","result","cosine")

    @classmethod
    def for_steps(cls,steps):
        """For trainers which evaluate immediately following the last step."""
        def make(params,**options):
            return cls(params,phase_steps=steps,**options)
        return make

    def __init__(self,params,lr=.1,*,phase_steps=None,endpoint_tolerance=.0005,**options):
        if (phase_steps is not None and (type(phase_steps)!=int or phase_steps<1)
                or not 0.<endpoint_tolerance<1.):
            raise ValueError("invalid boundary configuration")
        super().__init__(params,lr,**options)
        cfg,=self.param_groups
        cfg.update(phase_steps=phase_steps,endpoint_tolerance=endpoint_tolerance,tick=0)

    def load_state_dict(self,state_dict):
        super().load_state_dict(state_dict)
        cfg,=self.param_groups
        for key,p in zip(state_dict["param_groups"][0]["params"],cfg["params"],strict=True):
            for name in ("left","right"):
                if name in state_dict["state"].get(key,{}):
                    self.state[p][name]=state_dict["state"][key][name].to(p.device).clone()

    @torch.no_grad()
    def _adjust(self):
        self.invalidate()
        cfg,=self.param_groups
        if "endpoint_records" in cfg:
            raise RuntimeError("endpoint already adjusted")
        rows=[]
        for p in cfg["params"]:
            state=self.state.get(p,{})
            if p.ndim<2 or "audit" not in state or "left" not in state:
                continue
            w=p.flatten(1)
            entry=state["entry"]
            d=w.double()-entry.double()
            average=state["balance"]/state["audit"][0]
            h=state["contrast"].double()-average.double()*d
            left,right,_=sketch(d,h,cfg["rank"],split=cfg["split"])
            old=(state["left"].double(),state["right"].double())
            new=(left.double(),right.double())
            lam=cfg["penalty"]
            radius=radius_for(d,h)
            x,mu=trust(d,old,new,lam,radius)
            candidate=(w.double()+x).to(w)
            actual=candidate.double()-w.double()
            stats=assess(d,actual,old,new,lam,radius,mu,x)
            ok=torch.stack(stats[:3]).max()<=cfg["endpoint_tolerance"]
            chosen=torch.where(ok,candidate,w)
            move=chosen.double()-w.double()
            cosine=((d+move)*d).sum()/((d+move).norm()*d.norm()).clamp_min(1.e-60)
            values=torch.stack([state["scale"].double(),d.norm(),h.norm(),radius,mu,*stats,ok,
                                move.norm(),(d+move).norm(),cosine])
            if not torch.isfinite(values).all():
                raise ArithmeticError("nonfinite segment")
            rows.append([*d.shape,*values.tolist()])
            # Transport both centered displacement estimates by the same correction.
            state["contrast"].add_(average*(chosen-w))
            p.copy_(chosen.view_as(p))
        cfg["endpoint_records"]=rows

    @torch.no_grad()
    def step(self,closure=None,*,graph=False):
        cfg,=self.param_groups
        if "endpoint_records" in cfg:
            raise RuntimeError("call finish_task before the next phase")
        super().step(closure,graph=graph)
        cfg["tick"]+=1
        if cfg["phase_steps"]==cfg["tick"]:
            self._adjust()

    @torch.no_grad()
    def finish_task(self):
        cfg,=self.param_groups
        if cfg["phase_steps"] is not None and cfg["phase_steps"]!=cfg["tick"]:
            raise ValueError("phase ended before its declared boundary")
        if "endpoint_records" not in cfg:
            self._adjust()
        out=super().finish_task()
        out.update(segment=cfg.pop("endpoint_records"),segment_fields=list(self.fields),
                   endpoint_clock=cfg["tick"],before_readout=cfg["phase_steps"] is not None)
        cfg["tick"]=0
        return out
