"""Blockwise randomized responses with the same boundary rank as the fixed optimizer."""
import math
from pathlib import Path
import sys
import torch

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_paired_secant_v315.optimizer import blend
from matrix_split_v230.optimizer import merge, sketch, solve
from matrix_transfer_context_v265.optimizer import AdaptiveMetric

PREFIX=64
PILOT=32


def axes(d,rank):
    """Use the realized prefix only. Do not probe unidentified zero modes."""
    k=min(rank,max(1,min(d.shape)//4))
    reverse=d.size(0)>d.size(1)
    x=(d.T if reverse else d).double()
    val,u=torch.linalg.eigh(x@x.T)
    ev=val[-k:].flip(0).clamp_min(0.)
    keep=int((ev>ev.max()*1.e-12).sum())
    u=u[:,-k:].flip(1)[:,:keep]
    v=(x.T@u)/ev[:keep].sqrt()
    if reverse:
        u,v=v,u
    return u.to(d).contiguous(),v.to(d).contiguous()


def gate(pilot,num,den,variation):
    """Decision at the boundary. Each coordinate has the same predictable amplitude."""
    v0=pilot.double().clamp_min(1.e-60)
    s,v=num.double(),variation.double()
    log_e=.5*(s.square()/(v+v0)-torch.log1p(v/v0))
    slope=s/den.double().clamp_min(1.e-30)
    confidence=-torch.expm1((math.log(20*s.numel())-log_e).clamp_max(0.))
    confidence=confidence*(s>0).double()
    weight=slope.clamp_min(0.)*confidence
    return log_e,slope,weight,.75*confidence.max()


def certificate(w,g,proposal,step,delta,cost,s,cfg):
    """Bound writeback error against the shifted strongly convex problem."""
    actual=(w+(step+delta))-w
    inner=(g*actual).sum()
    normal=g.square().sum().clamp_min(1.e-30)
    v=actual-g*(inner.clamp_min(0.)/normal)
    z=v-delta
    if s['coeffs'] is not None:
        a,b=s['left'].to(w),s['right'].to(w)
        bz=z+cfg['penalty']*(a@(a.T@z)+(z@b)@b.T)
    else:
        bz=z
    dual=cost/(g*solve(g,s['coeffs'])).sum().clamp_min(1.e-30)
    residual=(bz-proposal+dual*g).norm()
    slack=dual*(-(g*v).sum()).clamp_min(0.)
    error=(actual-v).norm()+.5*(residual+torch.sqrt(residual.square()+4.*slack))
    norm=proposal.norm().clamp_min(1.e-25)
    half_excess=(inner-.5*(g*step).sum()).clamp_min(0.)/(norm*g.norm()).clamp_min(1.e-30)
    radius_excess=((actual-step).norm()-.5*step.norm()).clamp_min(0.)/norm
    return torch.stack((error/norm,half_excess,radius_excess))


def observe(s,g,w,proposal,x,cost,cfg):
    u,v=s['pulse_u'],s['pulse_v']
    z=((g@v)*u).sum(0)
    stats=s["pulse_stats"]
    pilot,total,energy,variance,prev,coeff=stats.unbind(0)
    # The coefficient in this product was drawn before the current batch.
    innovation=coeff*(z-prev)
    count=s["audit"][0]-PREFIX
    scoring=(count>PILOT).to(w)
    pilot.add_((1.-scoring)*innovation.square())
    total.add_(scoring*innovation)
    energy.add_(scoring*coeff.square())
    variance.add_(scoring*innovation.square())
    prev.copy_(z)
    work=-(x*g).sum()
    a=.5*torch.minimum(x.norm()/math.sqrt(u.size(1)),work.clamp_min(0.)/z.abs().sum().clamp_min(1.e-30))
    coeff.copy_(s["pulse_sign"]*a)
    delta=(u*coeff)@v.T
    cert=certificate(w,g,proposal,x,delta,cost,s,cfg)
    audit=s["pulse_audit"]
    audit[:6].add_(torch.stack([a.new_ones(()),(a>0.).to(w),x.square().sum(),delta.square().sum(),
                                (cert[0]>.005).to(w),(cert[1:].max()>.001).to(w)]))
    audit[6:].copy_(torch.maximum(audit[6:],cert))
    return x+delta


def combine(s,p,cfg):
    d=p.flatten(1)-s['entry']
    r=s['contrast']-(float(s['balance'])/float(s['audit'][0]))*d
    l,b,_=sketch(d,r,cfg["rank"])
    e,slope,weight,rho=gate(*s['pulse_stats'][:4])
    if not cfg["adopt"]:
        rho=torch.zeros_like(rho)
    m=weight.sqrt()
    la,ls=blend(l,s['pulse_u'].double()*m,rho)
    rb,rs=blend(b,s['pulse_v'].double()*m,rho)
    result=None
    if rho>1.e-10:
        result=(merge(s.get('left'),la.double(),la.size(1)),merge(s.get('right'),rb.double(),rb.size(1)))
    detail=dict(width=len(weight),evidence=e.tolist(),slope=slope.tolist(),
                information=s['pulse_stats'][2].tolist(),selected=int((weight>0).sum()),
                mix=float(rho),scores=weight.tolist(),left=ls.tolist(),right=rs.tolist(),
                audit=s['pulse_audit'].tolist())
    return result,detail


class ResponseMetric(AdaptiveMetric):
    """One dense parameter group. Signs are generated outside CUDA graph capture."""
    terms=("mass","matched","change","tail","best_error","gap","trace_error")
    audit_names=("attempted","active","step_sq","injected_sq","large_bound","large_excess",
                 "max_bound","max_half_work","max_radius")

    def __init__(self,params,lr=.1,*,probe_seed=409,adopt=True,enabled=True,**kwargs):
        super().__init__(params,lr,**kwargs)
        if len(self.param_groups)!=1:
            raise ValueError("one parameter group per instance")
        cfg,=self.param_groups
        if not (cfg["split"] and cfg["guard"] and isinstance(probe_seed,int) and 0<=probe_seed<2**31):
            raise ValueError("need a fixed nonnegative random seed and the guarded split update")
        cfg.update(adopt=bool(adopt),enabled=bool(enabled),probe_seed=probe_seed,round_index=0,
                   pulse_clock=0)

    def load_state_dict(self,state_dict):
        super().load_state_dict(state_dict)
        for s in self.state.values():
            for k in ('left','right'):
                if k in s:
                    s[k]=s[k].float()

    @torch.no_grad()
    def _signs(self,cfg):
        t=cfg["pulse_clock"]
        targets=[]
        for p in cfg["params"]:
            if p.ndim<2:
                continue
            s=self.state.get(p,{})
            if t==PREFIX and "audit" in s and "total" not in s and int(s["audit"][0])==PREFIX:
                u,v=axes(p.flatten(1)-s["entry"],cfg["rank"])
                if u.size(1):
                    s.update(pulse_u=u,pulse_v=v,pulse_sign=p.new_zeros(u.size(1)),
                             pulse_stats=p.new_zeros(6,u.size(1)),pulse_audit=p.new_zeros(9))
            if "pulse_sign" in s:
                if p.grad is None:
                    raise ValueError("a probed matrix needs consecutive gradients")
                targets.append(s["pulse_sign"])
        if t==PREFIX:
            self.invalidate()
        if not targets:
            return
        # Private step seed. No dependency on the global training generator or on adoption.
        key=cfg["probe_seed"]+0x9e3779b1*(t+(cfg["round_index"]<<20))
        gen=torch.Generator(device="cpu").manual_seed(key%(1<<32))
        sign=torch.randint(2,(sum(v.numel() for v in targets),),generator=gen,device='cpu')
        sign=sign.to(targets[0]).mul_(2.).sub_(1.)
        for dest,src in zip(targets,sign.split([v.numel() for v in targets]),strict=True):
            dest.copy_(src)

    @torch.no_grad()
    def step(self,closure=None,*,graph=False):
        cfg,=self.param_groups
        if cfg["enabled"] and cfg["pulse_clock"]>=PREFIX:
            self._signs(cfg)
        super().step(closure,graph=graph)
        cfg["pulse_clock"]+=1

    def _local(self,w,g,h,radius,s,cfg):
        proposal,x,cost=super()._local(w,g,h,radius,s,cfg)
        if "pulse_stats" in s:
            x=observe(s,g,w,proposal,x,cost,cfg)
        return proposal,x,cost

    @torch.no_grad()
    def finish_task(self):
        cfg,=self.param_groups
        changes=[]
        temporary=0
        index=0
        for p in cfg["params"]:
            s=self.state.get(p,{})
            if p.ndim<2 or "audit" not in s:
                continue
            if "pulse_stats" in s:
                temporary+=sum(v.nbytes for k,v in s.items() if k.startswith('pulse_'))
                update,detail=combine(s,p,cfg)
                changes.append((index,p,update,dict(index=index,**detail)))
            index+=1
        info=super().finish_task()
        cfg["pulse_clock"]=0
        cfg["round_index"]+=1
        info.update(probes=[],pulse_terms=list(self.terms),pulse_fields=list(self.audit_names),pulse_bytes=temporary)
        for index,p,update,detail in changes:
            if update is not None:
                a,b=update
                self.state[p].update(left=a,right=b)
                info["prior_stats"][index][-2:]=[float(a.square().sum()),float(b.square().sum())]
            info["probes"].append(detail)
        return info
