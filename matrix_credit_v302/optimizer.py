"""Use split path integrals to price accumulated motion in a two-sided metric."""
from pathlib import Path
import math
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_split_v230.optimizer import solve


def importance(work,contrast,d,r,imbalance=0.):
    """Dimensionless harmonic agreement. Negative work in either fold yields no credit."""
    a=(work+contrast).clamp_min(0.)/max(1.+imbalance,1.e-12)
    b=(work-contrast).clamp_min(0.)/max(1.-imbalance,1.e-12)
    both=2.*a*b/(a+b).clamp_min(1.e-30)
    energy=d.square()+r.square()
    e=energy.mean()
    return (both/work.abs().mean().clamp_min(1.e-30))*(2.*e/(energy+e).clamp_min(1.e-30))


def change(step,g,force,coeffs,progress):
    """Metric projection of an anchor correction with a relative progress floor."""
    aim=solve(-force,coeffs)
    normal=solve(g,coeffs)
    available=(-step*g).sum().clamp_min(0.)*(1.-progress)
    deficit=((aim*g).sum()-available).clamp_min(0.)
    dual=deficit/(normal*g).sum().clamp_min(1.e-30)
    correction=aim-dual*normal
    return step+correction,dual


class CreditMetric(AdaptiveMetric):
    credit_fields=("steps","active","request","change","reference_work","applied_work",
                   "price_before","price_after","peak_progress","peak_excess","peak_uphill")

    def __init__(self,params,lr=.1,*,restore=1.,progress=.8,**opts):
        if not (math.isfinite(restore) and 0.<=restore<=1. and 0.<=progress<=1.):
            raise ValueError("invalid credit controls")
        super().__init__(params,lr,**opts)
        for cfg in self.param_groups:
            cfg.update(restore=restore,progress=progress)

    def load_state_dict(self,state_dict):
        super().load_state_dict(state_dict)
        # Original compressed factors are FP32 for both master precisions.
        for s in self.state.values():
            for key in ("left","right"):
                if key in s:
                    s[key]=s[key].float()

    @torch.no_grad()
    def _prepare(self,p):
        s=self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim>=2:
            w=p.flatten(1)
            s.update(work=torch.zeros_like(w),work_alt=torch.zeros_like(w))
            if "credit" in s:
                s.update(price=s["credit"]/(1.+s["credit"]),usage=w.new_zeros(len(self.credit_fields)))

    def _local(self,w,g,h,radius,s,cfg):
        proposal,d,cost=super()._local(w,g,h,radius,s,cfg)
        sign=1.-2.*torch.floor(s["audit"][0]/cfg["span"]).remainder(2.)
        x=d
        if "price" in s and cfg["restore"]>0.:
            displacement=w-s["entry"]
            rate=cfg["restore"]*(cfg["lr"]/cfg["base"])/cfg["span"]
            force=rate*s["price"]*displacement
            x,dual=change(d,g,force,s["coeffs"],cfg["progress"])
            actual=(w+x)-w
            delta=actual-d
            rec=s["usage"]
            orig=-(g*d).sum()
            applied=-(g*actual).sum()
            den=(proposal.norm()+force.norm()).clamp_min(1.e-20)
            unit=den*g.norm().clamp_min(1.e-25)
            loss=((cfg["progress"]*orig-applied)/unit).clamp_min(0.)
            over=(delta.norm()-force.norm()).clamp_min(0.)/den
            charge=(force*d).sum()
            result=(force*actual).sum()
            rec[:8].add_(torch.stack([torch.ones_like(orig),dual>0.,force.norm(),delta.norm(),
                                      orig,applied,charge,result]))
            rec[8:].copy_(torch.maximum(rec[8:],torch.stack([loss,over,(-applied/unit).clamp_min(0.)])))
        movement=(w+x)-w
        work=-g*movement
        s["work"].add_(work)
        s["work_alt"].add_(work*sign)
        return proposal,x,cost

    @torch.no_grad()
    def finish_task(self):
        counts=[]
        updates=[]
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s=self.state.get(p,{})
                if "work" not in s:
                    continue
                ratio=float(s["balance"]/s["audit"][0])
                d=p.flatten(1)-s["entry"]
                r=s["contrast"]-ratio*d
                q=importance(s["work"],s["work_alt"],d,r,ratio)
                total=s.get("credit",0.)+q
                if not torch.isfinite(total).all():
                    raise ArithmeticError("nonfinite credit")
                usage=s.get("usage",p.new_zeros(len(self.credit_fields)))
                coverage=(q>0.).to(p).mean()
                row=[*d.shape,float(coverage),float(q.mean()),float((total/(1.+total)).mean()),*usage.tolist()]
                counts.append(row)
                updates.append((p,total))
        out=super().finish_task()
        for p,q in updates:
            self.state[p]["credit"]=q
        size=sum(v.nbytes for _,v in updates)
        out.update(credits=counts,credit_bytes=size,
                   credit_fields=["m","n","coverage","addition","next_price",*self.credit_fields])
        out["history_bytes"]+=size
        return out
