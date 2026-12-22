"""Estimate a new common direction in the complement of a shared gradient moment."""
import math
from pathlib import Path
import sys
import torch

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_joint_direction_v299.optimizer import JointDirection, RowDual, insensitive, record, coupled


def unit(x):
    return x/x.norm().clamp_min(1.e-28)


def remove(x,n):
    for _ in range(2):
        x = x-((x@n).unsqueeze(-1)*n)
    return x


def residuals(pair,prior,normal):
    """Separate residual signal size from agreement. Do not use a one-sided signal."""
    n = unit(prior.double())
    x = pair.double()
    z = remove(x,n)
    size = z.norm(dim=1)
    conf = x.norm(dim=1)
    y = z/size[:,None].clamp_min(1.e-28)
    good = ((size>1.e-6*conf).all() & (prior.norm()>1.e-12))
    agree = (y[0]@y[1]).clamp(0.,1.)
    rate = torch.where(good,agree,0.)
    # Work neutrality must be imposed inside the historical complement.
    a = remove(unit(normal.double()),n)
    a = torch.where(a.norm()>1.e-12,unit(a),0.)
    v = remove(y*conf[:,None],a)*rate
    return v,rate,size.mean(),((v@n).abs().max())


class ResidualGauge(JointDirection):
    extra_fields = ("past","residual","agreement","peak_project","peak_past")

    @classmethod
    def factory(cls):
        bank = {}
        def make(params,**opts):
            op=cls(params,**opts)
            op.param_groups[0]["bank"]=bank
            return op
        return make

    def __init__(self,params,lr=.1,**kwargs):
        super().__init__(params,lr,**kwargs)
        cfg,=self.param_groups
        cfg["bank"]={}

    def load_state_dict(self,state_dict):
        prior=self.param_groups[0]["bank"]
        super().load_state_dict(state_dict)
        cfg,=self.param_groups
        pending=dict(cfg["bank"])
        prior.clear()
        prior.update(pending)
        cfg["bank"]=prior

    @torch.no_grad()
    def _prepare(self,p):
        s=self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if "joint" in s:
            s["extra"]=p.new_zeros(len(self.extra_fields))

    def _local(self,w,g,h,radius,s,cfg):
        p,d,cost=RowDual._local(self,w,g,h,radius,s,cfg)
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
        prior=cfg["bank"].get(tuple(w.shape))
        buf=s["gauge"]
        buf[8:10].add_(conf.to(w))
        buf[10].add_(agree.to(w))
        buf[11].add_(scale)
        if prior is None:
            return p,d,cost
        prior=prior.to(device=w.device)
        v,weight,size,orth=residuals(mix,prior,g.double().sum(0))
        step,stats=coupled(w,g,d,v,scale*(cfg["orientation"]*rate),cfg["split_tol"])
        actual=(w+step)-(w+d)
        denom=d.norm().double()+scale*rate*(w+d-(w+d).mean(0)).double().norm()/math.sqrt(min(w.size(0)-1,w.size(1)))
        error=(actual.double()@unit(prior)).norm()/denom.clamp_min(1.e-20)
        ok=(error<=cfg["split_tol"]) & (orth<=1.e-7)
        final=torch.where(ok,step,d)
        stats[1:3].mul_(ok)
        stats[6:8].mul_(ok)
        buf[:8].add_(stats[:8])
        buf[12:].copy_(torch.maximum(buf[12:],stats[8:]))
        val=s["extra"]
        val[:3].add_(torch.stack([torch.ones_like(size),size,weight]).to(val))
        val[3:].copy_(torch.maximum(val[3:],torch.stack([orth,error]).to(val)))
        return p,final,cost

    @torch.no_grad()
    def finish_task(self):
        cfg,=self.param_groups
        bank=cfg["bank"]
        additions={}
        records=[]
        for p in cfg["params"]:
            s=self.state.get(p,{})
            if "extra" not in s:
                continue
            key=tuple(s["total"].shape)
            # A single aggregate per shape, independent of phase count.
            x=s["joint"].double()
            e=s["energy_joint"].double()
            l=s["weight"].double()
            den=l.square()-e
            signal=(x.square().sum(1)-e)/den.clamp_min(1.e-30)
            length=torch.where(den>1.e-6*e,signal.clamp(0.,1.).sqrt(),0.)
            u=x/x.norm(dim=1,keepdim=True).clamp_min(1.e-25)
            support=(u[0]@u[1]).clamp(0.,1.)
            gate=s["gauge"][11].double()/s["audit"][0].clamp_min(1.)
            value=(length[:,None]*u).mean(0)*support*gate
            if not torch.isfinite(value).all():
                raise ArithmeticError("nonfinite direction")
            if value.norm()>1.e-12:
                additions[key]=additions.get(key,0.)+value
            old=bank.get(key)
            records.append([*key,float(old.norm()) if old is not None else 0.,
                            float(value.norm()),*s["extra"].tolist()])
        out=super().finish_task()
        for k,x in additions.items():
            bank[k]=bank[k].to(x)+x if k in bank else x
        memory=sum(v.nbytes for v in bank.values())
        out.update(shared=records,shared_fields=["m","n","prior","added",*self.extra_fields],
                   group_bytes=memory,group_shapes=len(bank))
        out["history_bytes"]+=memory
        return out
