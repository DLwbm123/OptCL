"""A cross-checked secant direction, with the same trace and rank as split motion."""
from pathlib import Path
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_split_v230.optimizer import merge,sketch


def windows(s,w,g,span):
    # Two alternating first-window averages and two disjoint late EMAs.
    step=s["audit"][0]
    side=step.remainder(2.)
    fold=torch.stack((1.-side,side))
    initial=(step<2*span).to(w)
    begin=fold*initial
    end=fold*(1.-initial)*(2./(span+1.))
    s["head_count"].add_(begin)
    s["tail_weight"].lerp_(torch.ones_like(end),end)
    offset=w-s["entry"]
    for name,x in (("pos",offset),("grad",g)):
        s[name+"_start"].addcmul_(begin[:,None,None],x)
        s[name+"_end"].lerp_(x,end[:,None,None])


def difference(s,name):
    line=s[name+"_start"].double()/s["head_count"].double().clamp_min(1.)[:,None,None]
    back=s[name+"_end"].double()/s["tail_weight"].double().clamp_min(1.e-25)[:,None,None]
    return back-line


def agreement(x):
    a,b=x.flatten(1)
    return (2.*(a@b)/(a.square().sum()+b.square().sum()).clamp_min(1.e-60)).clamp(0.,1.)


def trust(dx,dy):
    score=dx.flatten(1)@dy.flatten(1).T
    a,b=score.amin(),score.amax()
    weight=dx.flatten(1).norm(dim=1).amax()*dy.flatten(1).norm(dim=1).amax()
    ratio=torch.where(a>1.e-8*weight,a/b.clamp_min(1.e-60),0.)
    x,y=agreement(dx),agreement(dy)
    gain=ratio*x*y
    return gain,torch.stack([a,b,x,y,ratio,gain])


def blend(base,g,rho):
    """Nearest PSD approximation of a convex mixture at fixed rank and trace."""
    k=base.size(1)
    b=base.double()
    mass=b.square().sum()
    if not (mass>1.e-20 and rho>1.e-10 and g.norm()>1.e-20):
        return base,torch.stack((mass,mass,*([mass*0.]*5)))
    f=torch.cat([(1.-rho).sqrt()*b,(rho*mass).sqrt()*g/g.norm()],dim=1)
    short=f.size(0)<=f.size(1)
    gram=f@f.T if short else f.T@f
    ev,basis=torch.linalg.eigh(gram)
    order=basis[:,-k:].flip(1)
    val=ev[-k:].flip(0).clamp_min(0.)
    if not short:
        order=torch.linalg.qr(f@order,mode="reduced").Q
    tail=ev[:-k].clamp_min(0.)
    add=tail.sum()/k
    out=(order*(val+add).sqrt()).float().contiguous()
    z=out.double()
    zs=z.T@z
    exact=tail.square().sum()+k*add.square()
    measured=gram.square().sum()+zs.square().sum()-2.*(z.T@f).square().sum()
    changed=zs.square().sum()+(b.T@b).square().sum()-2.*(z.T@b).square().sum()
    adjust=(measured-exact).abs()/mass.square()
    trace_error=(z.square().sum()/mass-1.).abs()
    info=torch.stack((mass,z.square().sum(),changed.clamp_min(0.).sqrt()/mass,
                      tail.sum()/mass,exact.sqrt()/mass,adjust,trace_error))
    return out,info


def combine(s,p,rank,span):
    d=p.flatten(1)-s["entry"]
    r=s["contrast"]-(float(s["balance"])/float(s["audit"][0]))*d
    left,right,_=sketch(d,r,rank)
    dx,dy=difference(s,"pos"),difference(s,"grad")
    rho,record=trust(dx,dy)
    ready=(s["head_count"].amin()>=span)&(s["tail_weight"].amin()>=.5)
    rho=rho*ready
    y=dy.mean(0)
    a,fa=blend(left,y,rho)
    b,fb=blend(right,y.T,rho)
    history=None
    if rho>1.e-10:
        k=left.size(1)
        history=(merge(s.get("left"),a.double(),k),merge(s.get("right"),b.double(),k))
    return history,[int(ready),float(rho),*record.tolist(),*fa.tolist(),*fb.tolist()]


class SecantMetric(AdaptiveMetric):
    terms=("mass","matched","change","tail","best_error","gap","trace_error")
    def __init__(self,params,lr=.1,*,secants=True,**kwargs):
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            if not cfg["split"]:
                raise ValueError("split motion is required")
            cfg["secants"]=secants

    def load_state_dict(self,state_dict):
        super().load_state_dict(state_dict)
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
        cfg=next(c for c in self.param_groups if any(q is p for q in c["params"]))
        if p.ndim>=2 and cfg["secants"]:
            for name in ("pos_start","pos_end","grad_start","grad_end"):
                s[name]=p.new_zeros(2,*s["entry"].shape)
            s.update(head_count=p.new_zeros(2),tail_weight=p.new_zeros(2))

    def _local(self,w,g,h,radius,s,cfg):
        if "head_count" in s:
            windows(s,w,g,cfg["span"])
        return super()._local(w,g,h,radius,s,cfg)

    @torch.no_grad()
    def finish_task(self):
        updates=[]
        temp=0
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s=self.state.get(p,{})
                if p.ndim<2 or "audit" not in s:
                    continue
                if "head_count" not in s:
                    updates.append(None)
                    continue
                temp+=sum(s[x].nbytes for x in ("pos_start","pos_end","grad_start","grad_end",
                                                  "head_count","tail_weight"))
                value,row=combine(s,p,cfg["rank"],cfg["span"])
                updates.append((p,value,row))
        info=super().finish_task()
        stats=[]
        for i,item in enumerate(updates):
            if item is None:
                continue
            p,value,row=item
            if value is not None:
                a,b=value
                self.state[p].update(left=a,right=b)
                info["prior_stats"][i][-2:]=[float(a.square().sum()),float(b.square().sum())]
            stats.append([i,*row])
        keys=["index","ready","weight","min_product","max_product","position","gradient",
              "ratio","raw_weight"]+[prefix+t for prefix in ("left_","right_") for t in self.terms]
        info.update(secants=stats,secant_fields=keys,window_bytes=temp)
        return info
