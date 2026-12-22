"""Epigraph optimization of learning and memory costs with a certified scalar search."""
from pathlib import Path
import sys
import math
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_split_v230.optimizer import soften,descent


def spectrum(f):
    q,r=torch.linalg.qr(f.double(),mode="reduced")
    val,u=torch.linalg.eigh(r@r.T)
    return q@u,torch.nn.functional.pad(val.clamp_min(0.),(0,1))


def modes(a,b,scale,penalty):
    u,l=spectrum(a)
    v,r=spectrum(b)
    # Last row and column stand for the two orthogonal complements.
    cost=(scale.double().reciprocal()-1.)+(penalty/scale.double())*(l[:,None]+r[None,:])
    return u,v,cost


def split_energy(p,n,u,v,k):
    """Three joint spectral measures without Kronecker bases."""
    def triple(x,y,dims):
        return torch.stack((x.square().sum(dims),y.square().sum(dims),(x*y).sum(dims)))
    a,b,c,d=u.T@p,u.T@n,p@v,n@v
    l=triple(a,b,1)
    r=triple(c,d,0)
    all_=triple(p,n,(0,1))
    j,h=a@v,b@v
    mid=torch.stack((j.square(),h.square(),j*h))
    rest=all_-l.sum(1)-r.sum(1)+mid.sum((1,2))
    top=torch.cat((mid,(l-mid.sum(2)).unsqueeze(2)),2)
    bottom=torch.cat((r-mid.sum(1),rest[:,None]),1).unsqueeze(1)
    pp,nn,pn=torch.cat((top,bottom),1)
    pp,nn=pp.clamp_min(0.),nn.clamp_min(0.)
    limit=(pp*nn).sqrt()
    return torch.stack((k,pp,nn,pn.clamp(-limit,limit))).flatten(1)


def search(data,rounds):
    """Simultaneous dual search across all active matrices on this device."""
    k,pp,nn,pn=data.unbind(1)
    lo=torch.zeros_like(k[:,:1])
    hi=torch.ones_like(lo)
    def evaluate(t):
        z=(1.-t)/((1.-t)+t*k)
        mu=(z*pn).sum(1,keepdim=True).clamp_min(0.)/(z*nn).sum(1,keepdim=True).clamp_min(1.e-80)
        w=z*mu
        first=((z-1.).square()*pp-2.*(z-1.)*w*pn+w.square()*nn).sum(1,keepdim=True)
        second=(k*(z.square()*pp-2.*z*w*pn+w.square()*nn)).sum(1,keepdim=True)
        return mu,first-second
    for _ in range(rounds):
        t=(lo+hi)*.5
        _,gap=evaluate(t)
        lo,hi=torch.where(gap<0.,t,lo),torch.where(gap<0.,hi,t)
    # The left endpoint also covers a pure present-cost optimum at zero.
    return torch.cat((lo,evaluate(lo)[0]),1)


def reassemble(y,u,v,z):
    base=z[-1,-1]
    l=z[:-1,-1:]-base
    r=z[-1:,:-1]-base
    joint=z[:-1,:-1]-base-l-r
    a,b=u.T@y,y@v
    return base*y+u@(l*a)+(b*r+u@(joint*(a@v)))@v.T


def distance_bound(station,lower,slack):
    """The dual gap controls the distance from the Lagrangian's exact minimizer."""
    residual=station.norm()/lower
    return residual+(slack/lower+residual.square()).sqrt()


def solution(p,n,system,left,right,scale,penalty,dual):
    """Recheck feasibility and curvature directly with the original factors."""
    u,v,k=system
    t,mu=dual.unbind()
    z=(1.-t)/((1.-t)+t*k)
    raw=reassemble(p-mu*n,u,v,z)
    x=raw-n*((raw*n).sum().clamp_min(0.)/n.square().sum().clamp_min(1.e-80))
    prior=scale.double().reciprocal()-1.
    a,b=left.double(),right.double()
    hx=prior*x+penalty*(prior+1.)*(a@(a.T@x)+(x@b)@b.T)
    first=(x-p).square().sum()
    second=(hx*x).sum().clamp_min(0.)
    # The dual lower bound uses the Lagrangian at x minus its residual correction.
    station=(1.-t)*(x-p+mu*n)+t*hx
    lower=(1.-t)+t*prior
    slack=(torch.maximum(first,second)-(1.-t)*first-t*second
           -2.*(1.-t)*mu*(x*n).sum()).clamp_min(0.)
    certificate=distance_bound(station,lower,slack)
    return x,first,second,certificate


class Epigraph(AdaptiveMetric):
    epi_fields=("count","accepted","history_weight","present_only","contact","first","second",
                "reference_max","candidate_max","old_length","new_length","old_work","new_work",
                "peak_solve","peak_write","peak_total","peak_uphill","peak_excess","peak_rejected")

    def __init__(self,params,lr=.1,*,rounds=44,tol=.001,**kwargs):
        if type(rounds) is not int or not 0<=rounds<=50 or not 0.<tol<1.:
            raise ValueError("invalid precision")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(rounds=rounds,tol=tol)

    def load_state_dict(self,state_dict):
        super().load_state_dict(state_dict)
        for old,cfg in zip(state_dict["param_groups"],self.param_groups,strict=True):
            for idx,p in zip(old["params"],cfg["params"],strict=True):
                if idx not in state_dict["state"]:
                    continue
                new=self.state[p]
                src=state_dict["state"][idx]
                for name in ("left","right","epi"):
                    if name in src:
                        new[name]=src[name].to(p.device).clone()
                if "system" in src:
                    new["system"]=tuple(x.to(p.device).clone() for x in src["system"])

    @torch.no_grad()
    def _prepare(self,p):
        s=self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if s.get("coeffs") is not None:
            cfg=next(c for c in self.param_groups if any(q is p for q in c["params"]))
            s["system"]=modes(s["left"],s["right"],s["scale"],cfg["penalty"])
            s["epi"]=p.new_zeros(len(self.epi_fields),dtype=torch.float64)

    def _kernel(self,active):
        batches={}
        for p,cfg in active:
            s=self.state[p]
            if "system" not in s:
                super()._kernel([(p,cfg)])
                continue
            g=p.grad.flatten(1)
            s["m"].lerp_(g,1.-cfg["beta"])
            prop=-soften(torch.lerp(g,s["m"],cfg["beta"]),cfg["iterations"])
            n=g.double()
            n=n/n.norm().clamp_min(1.e-80)
            z=split_energy(prop.double(),n,*s["system"])
            key=(p.device,cfg["rounds"])
            batches.setdefault(key,[]).append((p,cfg,s,g,prop,n,z))
        for (_,rounds),batch in batches.items():
            length=max(b[-1].size(1) for b in batch)
            d=torch.stack([torch.nn.functional.pad(b[-1],(0,length-b[-1].size(1))) for b in batch])
            for entry,dual in zip(batch,search(d,rounds).unbind(0),strict=True):
                self._apply(*entry[:-1],dual)

    def _apply(self,p,cfg,s,g,prop,n,dual):
        w=p.flatten(1)
        radius=math.sqrt(g.numel())*cfg["rms"]*(cfg["lr"]/cfg["base"])
        denom=max(radius,1.e-30)
        v=prop.double()
        x,f,h,bound=solution(v,n,s["system"],s["left"],s["right"],s["scale"],cfg["penalty"],dual)
        candidate=(w.double()+radius*x).to(w)
        actual=(candidate.double()-w.double())/denom
        rounding=(actual-x).norm() if radius>0. else x.new_zeros(())
        error=bound+rounding
        up=(n*actual).sum().clamp_min(0.)
        # Evaluate both objectives on the same-state reference after rounding.
        proposed=radius*s["scale"]*prop
        orig,price=descent(proposed,g,s["coeffs"])
        fallback=w+orig
        y=(fallback.double()-w.double())/denom
        ref=(y-v).square().sum()
        reg=((s["scale"].double().reciprocal()-1.)*y.square().sum()+
             cfg["penalty"]/s["scale"].double()*((s["left"].double().T@y).square().sum()+
                                                  (y@s["right"].double()).square().sum()))
        other=torch.maximum(ref,reg)
        post=((s["scale"].double().reciprocal()-1.)*actual.square().sum()+
              cfg["penalty"]/s["scale"].double()*((s["left"].double().T@actual).square().sum()+
                                                  (actual@s["right"].double()).square().sum()))
        value=torch.maximum((actual-v).square().sum(),post)
        extra=(value-other).clamp_min(0.)
        ok=(error<=cfg["tol"]) & (up<=cfg["tol"]) & (extra<=cfg["tol"]) & torch.isfinite(error)
        new=torch.where(ok,candidate,fallback)
        delta=new-w
        work=-(g*delta).sum()
        one=torch.ones_like(work)
        stats=s["epi"]
        t,mu=dual.unbind()
        stats[:13].add_(torch.stack((one,ok,t,t==0.,mu>0.,f,h,other,value,y.norm(),
                       delta.double().norm()/denom,-(g*(fallback-w)).sum(),work)))
        peaks=torch.stack((bound,rounding,error,up,extra,torch.where(ok,0.,error)))
        peaks[:5].mul_(ok)
        stats[13:].copy_(torch.maximum(stats[13:],peaks))
        count=s["audit"][0]
        sign=1.-2.*torch.floor(count/cfg["span"]).remainder(2.)
        s["contrast"].add_(delta*sign)
        s["balance"].add_(sign)
        sq,gsq=delta.square().sum(),g.square().sum()
        uphill=(-work).clamp_min(0.)/(sq*gsq).sqrt().clamp_min(1.e-30)
        s["audit"].add_(torch.stack((one,one,proposed.square().sum(),sq,(proposed-delta).square().sum(),
                        work,(work<0.).to(g),price,uphill,(price>0.).to(g),s["scale"],gsq,
                        one*radius**2,-(proposed*g).sum())))
        p.copy_(new.view_as(p))

    @torch.no_grad()
    def finish_task(self):
        rows=[s["epi"].tolist() for s in self.state.values() if "epi" in s]
        info=super().finish_task()
        info.update(epigraph=rows,epigraph_fields=list(self.epi_fields),epigraph_bound_version=2)
        return info
