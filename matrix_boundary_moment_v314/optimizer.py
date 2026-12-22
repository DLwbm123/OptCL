"""A final common-direction optimizer step estimated from paired gradient moments."""
from itertools import combinations
from pathlib import Path
import math
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_row_dual_v276.optimizer import RowDual


def unit(x):
    return x/x.norm(dim=-1,keepdim=True).clamp_min(1.e-28)


def signed_hull(rows):
    """Small exact active-set search with an independently evaluated dual gap."""
    if rows.ndim!=2 or rows.size(0)!=4:
        raise ValueError("expected four constraints")
    # For a dependent face, a point in its hull also belongs to a smaller face.
    rows=rows.double()
    gram=rows@rows.T
    eye=torch.eye(4,dtype=rows.dtype,device=rows.device)
    choices=[eye]
    for width in range(2,5):
        blocks=torch.stack([eye[list(k)] for k in combinations(range(4),width)])
        origin=blocks[:,:1,:]
        basis=blocks[:,1:,:]-origin
        a=basis@gram@basis.transpose(1,2)
        b=basis@gram@origin.transpose(1,2)
        z=(-torch.linalg.pinv(a,hermitian=True,rtol=1.e-12)@b).transpose(1,2)
        bary=(origin+z@basis).squeeze(1)
        # Clipping creates a further feasible dual point, never a lower bound.
        bary=bary.clamp_min(0.)
        choices.append(bary/bary.sum(1,keepdim=True))
    candidates=torch.cat(choices)@rows
    y=candidates[candidates.square().sum(1).argmin()]
    u=y.norm()
    d=unit(y)
    lower=(rows@d).min()
    err=(2.*(1.-lower/u.clamp_min(1.e-28)).clamp_min(0.)).sqrt()
    return d,lower,u,err


def accumulate(s,g,b):
    # Only a pair of normalized, temporally aggregated gradient products survives.
    a=g.double()
    d=b.double()
    centered=a-a.mean(0)
    delta=d-d.mean()
    den=centered.norm()*delta.norm()
    v=(delta@centered)/den.clamp_min(1.e-28)
    fold=s["audit"][0].remainder(2.).double()
    mask=torch.stack([1.-fold,fold])
    s["sum_joint"].add_(mask[:,None]*v)
    z=torch.stack((v.norm(),v.square().sum(),a.sum(0).square().sum()/a.size(0),
                   a.square().sum(),d.sum().square()/d.numel(),d.square().sum(),
                   torch.ones_like(den)))
    s["sum_weight"].add_(mask[:,None]*z)


def evidence(s):
    x=s["sum_joint"]
    weight,norm,common,total,dc,dt,count=s["sum_weight"].T
    den=weight.square()-norm
    rho=torch.where(den>1.e-6*norm,((x.square().sum(1)-norm)/den.clamp_min(1.e-30)).clamp(0.,1.),0.).sqrt()
    u=unit(x)
    gate=(s["dual"][0]/s["audit"][0].clamp_min(1.)).double().clamp(0.,1.)
    ratio=(common/total.clamp_min(1.e-28)).amax()
    ratio_v=(dc/dt.clamp_min(1.e-28)).amax()
    return u,rho,gate,ratio,ratio_v,count


def choose(w,u,history,rate,sense,tol):
    """No optimizer step is taken when the two halves cannot be separated."""
    m,n=w.shape
    ref=unit(history)
    direction,lower,upper,err=signed_hull(torch.cat((u,-ref)))
    spread=torch.maximum((u[0]-u[1]).norm(),(ref[0]-ref[1]).norm())*.5
    x=w.double()
    size=(x-x.mean(0)).norm()/math.sqrt(min(m-1,n))
    certified=(lower>spread+1.e-8)&(size>1.e-12)
    radius=size*rate
    delta=sense*direction*radius/math.sqrt(m)
    y=(x+delta).to(w)
    actual=y.double()-x
    unit_size=radius.clamp_min(1.e-20)
    rounding=(actual-delta).norm()/unit_size
    common=(actual-actual.mean(0)).norm()/unit_size
    score=actual.mean(0)*math.sqrt(m)/unit_size*sense
    pos=(u@score).min()
    neg=-(ref@score).max()
    passed=(err+rounding<=tol)&(common<=tol)&(pos>0.)&(neg>0.)
    valid=certified&passed
    out=torch.where(valid,y,w)
    return out,torch.stack([certified,valid,lower,upper,spread,err,rounding,common,
                            pos,neg,size,radius,(out.double()-x).norm()])


class MomentStep(RowDual):
    measured=("tried","accepted","lo","hi","spread","bound","rounding","center",
              "current_support","past_support","unit_radius","limit","moved")
    fields_boundary=("m","n","count_a","count_b","coherence_a","coherence_b","agreement",
                     "gate","row_fraction","vector_fraction","eligible","history",*measured)

    @classmethod
    def factory(cls):
        moments={}
        def build(params,**opts):
            op=cls(params,**opts)
            op.param_groups[0]["moments"]=moments
            return op
        return build

    def __init__(self,params,lr=.1,*,sense=1,boundary_tolerance=.0005,**kwargs):
        if sense not in (-1,0,1) or not 0.<boundary_tolerance<1.:
            raise ValueError("invalid boundary parameters")
        super().__init__(params,lr,**kwargs)
        cfg,=self.param_groups
        cfg.update(moments={},sense=sense,boundary_tolerance=boundary_tolerance)

    def load_state_dict(self,state_dict):
        live=self.param_groups[0]["moments"]
        super().load_state_dict(state_dict)
        cfg,=self.param_groups
        old=dict(cfg["moments"])
        live.clear()
        live.update({k:v.clone() for k,v in old.items()})
        cfg["moments"]=live
        for key,p in zip(state_dict["param_groups"][0]["params"],cfg["params"],strict=True):
            for name in ("sum_joint","sum_weight","left","right"):
                if name in state_dict["state"].get(key,{}):
                    self.state[p][name]=state_dict["state"][key][name].to(p.device).clone()

    @torch.no_grad()
    def _prepare(self,p):
        s=self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        cfg,=self.param_groups
        if "total" not in s or not cfg["sense"]:
            return
        def number(is_matrix):
            return sum(q.device==p.device and q.dtype==p.dtype and q.ndim>0 and
                       (q.ndim>=2)==is_matrix and q.size(0)==p.size(0) for q in cfg["params"])
        if number(True)==number(False)==1:
            s["sum_joint"]=p.new_zeros((2,p.flatten(1).size(1)),dtype=torch.float64)
            s["sum_weight"]=p.new_zeros((2,7),dtype=torch.float64)

    def _kernel(self,active):
        pairs={(p.device,p.dtype,p.numel()):p.grad for p,cfg in active if p.ndim==1}
        for p,cfg in active:
            s=self.state[p]
            if "sum_joint" in s:
                b=pairs.get((p.device,p.dtype,p.size(0)))
                if b is not None:
                    accumulate(s,p.grad.flatten(1),b)
        super()._kernel(active)

    @torch.no_grad()
    def finish_task(self):
        cfg,=self.param_groups
        history=cfg["moments"]
        added={}
        records=[]
        for p in cfg["params"]:
            s=self.state.get(p,{})
            if "sum_joint" not in s:
                continue
            w=p.flatten(1)
            key=tuple(w.shape)
            u,rho,gate,r,rv,count=evidence(s)
            agree=(u[0]@u[1]).clamp(0.,1.)
            allowed=bool((rho.min()>0.)&(count.min()>=2)&(gate>=.5)&(agree>0.)&
                         (r<=cfg["threshold"])&(rv<=cfg["threshold"]))
            past=history.get(key)
            ready=past is not None and bool(past.norm(dim=1).min()>1.e-10)
            data=u.new_zeros(len(self.measured))
            if allowed:
                weight=gate*rho.min()*agree
                added[key]=weight*u
                if ready:
                    result,data=choose(w,u,past.to(u),weight,cfg["sense"],cfg["boundary_tolerance"])
                    # This correction is part of the final optimizer step.
                    sign=1.-2.*torch.floor((s["audit"][0]-1.)/cfg["span"]).remainder(2.)
                    s["contrast"].add_(sign*(result-w))
                    p.copy_(result.view_as(p))
            record=[*key,*count.tolist(),*rho.tolist(),float(agree),float(gate),float(r),
                    float(rv),int(allowed),int(ready),*data.tolist()]
            if not all(math.isfinite(x) for x in record):
                raise ArithmeticError("nonfinite boundary solution")
            records.append(record)
        out=super().finish_task()
        for k,x in added.items():
            history[k]=history[k].to(x)+x if k in history else x
        memory=sum(v.nbytes for v in history.values())
        out.update(boundary=records,boundary_fields=list(self.fields_boundary),
                   group_bytes=memory,group_shapes=len(history))
        out["history_bytes"]+=memory
        return out
