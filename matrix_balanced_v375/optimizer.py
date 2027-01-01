"""Negative controls for a frozen optimizer. The candidate uses the original factory."""
import math
import torch
from matrix_probe_v364.optimizer import normalized


def matched(before,proposed,target,g):
    """Closest Euclidean step subject to matching each matrix's length and slope."""
    w=before.double()
    p=proposed.double()-w
    x=target.double()-w
    g=g.double()
    def dot(a,b):
        return (a*b).sum((1,2),keepdim=True)
    def norm(a):
        return dot(a,a).sqrt()
    n=norm(g)
    axis=g/n.clamp_min(1e-100)
    parallel=axis*dot(axis,x)
    radius=norm(x-parallel)
    direction=p-axis*dot(axis,p)
    # Pick an extreme coordinate without consulting the candidate direction.
    ix=axis.flatten(1).abs().argmin(-1,keepdim=True)
    unit=torch.zeros_like(axis.flatten(1)).scatter_(1,ix,1.).view_as(axis)
    alt=unit-axis*dot(axis,unit)
    flat=norm(direction)<=1.e-10*norm(p)
    direction=torch.where(flat,alt,direction)
    d=parallel+direction*(radius/norm(direction).clamp_min(1e-100))
    actual=(w+d).to(before.dtype)
    same=(target==proposed).all((1,2),keepdim=True)
    actual=torch.where(same,proposed,actual)
    y=actual.double()-w
    err=torch.stack([(norm(y)-norm(x)).abs().sum(),norm(x).sum(),
                     dot(y-x,g).abs().sum(),(n*norm(x)).sum(),dot(y-x,y-x).sum(),
                     dot(x-p,x-p).sum(),(flat & ~same).sum().double(),
                     (~same).sum().double()])
    return actual,err


from matrix_marginal_v372.optimizer import MarginalAdam as Parent,make as candidate,solve
from matrix_window_v363.optimizer import merge


class Control(Parent):
    def __init__(self,params,arm,p):
        super().__init__(params,lr=p["lr_adam"],gain=p["constant"],mode=p["primary"],diagnostics=False)
        if arm not in ("sign","reset","matched","placebo"):
            raise ValueError("unrecognized control")
        self.param_groups[0]["mode"]=arm
        self.checks=self.param_groups[0]["params"][0].new_zeros(8,dtype=torch.double)

    @torch.no_grad()
    def step(self,closure=None):
        if closure is not None:
            raise ValueError("provide gradients before calling step")
        if self.layout is None:
            self._prepare()
        group=self.param_groups[0]
        mode=group["mode"]
        if not 0<=group["gain"]<=.055 or group["eps"]<=0:
            raise ValueError("invalid calibration")
        if any(p.grad is None or p.grad.layout!=torch.strided or p.dtype!=torch.float32
               for p in group["params"]):
            raise ValueError("fixed parameter set and strided FP32 gradients required")
        # Adam populates its own state before extra entries are added.
        upcoming=group["tick"]+1
        if mode=="matched" and upcoming>40 and upcoming%5==0:
            before={x:x.clone() for x in group["params"]if x.ndim>=2}
        torch.optim.Adam.step(self)
        tick=group["tick"]+1
        group["tick"]=tick
        sample=(tick-1)%10==0
        refresh=tick%20==0
        correct=tick>40 and tick%5==0 and group["lr"]>0 and group["gain"]>0
        if not (sample or refresh or correct):
            return
        for j,ps in enumerate(self.layout):
            p=ps[0]
            s=self.state[p]
            m,n=p.flatten(1).shape
            count=len(ps)
            if "basis" not in s:
                s.update(basis=p.new_zeros(count,n,32),energy=p.new_zeros(count,32),
                         target=p.new_zeros(count,m,32))
                if mode=="sign":
                    rng=torch.Generator(device=p.device)
                    rng.manual_seed(209893+group["seed"]+j*193939)
                    s["sign"]=torch.randint(0,2,(count,n,1),generator=rng,device=p.device).float()*2.-1.
            if sample:
                g=torch.stack([v.grad.flatten(1) for v in ps])
                width=min(8,m)
                rng=torch.Generator(device=p.device)
                rng.manual_seed(group["seed"]+j*1000003+tick-1)
                om=torch.randn(count,m,width,generator=rng,device=p.device,dtype=p.dtype)
                e=normalized(g).mT@(om/math.sqrt(width))
                if mode=="sign":
                    e=e*s["sign"]
                s["rows"]=torch.cat([s["rows"],e],2) if "rows"in s else e
            if not (correct or refresh):
                continue
            w=torch.stack([v.flatten(1) for v in ps])
            if correct:
                d=w.new_ones(count,1,n)
                raw=w
                w,log=solve(w,s["basis"],s["target"],s["shrink"],d,False)
                if mode=="matched":
                    old=torch.stack([v.flatten(1)for v in map(before.get,ps)])
                    grad=torch.stack([v.grad.flatten(1)for v in ps])
                    w,err=matched(old,raw,w,grad)
                    self.checks.add_(err)
                for v,u in zip(ps,w.unbind(),strict=True):
                    v.copy_(u.reshape_as(v))
            if refresh:
                if "pending"in s:
                    e,y=s.pop("pending")
                    target=s["entry"] if mode=="reset" and tick>40 else s["target"]
                    q,t,ev=merge(s["basis"],target,s["energy"].double(),e,y,
                               torch.ones(count,e.size(2),dtype=torch.double,device=p.device))
                    s.update(basis=q.float(),target=t.float(),energy=ev.float())
                    rho=(ev/ev[:,:1].clamp_min(1e-30)).float()
                    s["shrink"]=group["gain"]*(1.-(1.+rho).pow(-5))
                    if mode=="reset":
                        s["entry"]=w@s["basis"]
                incoming=s.pop("rows")
                s["pending"]=(incoming,w@incoming)

    def report(self):
        if self.param_groups[0]["mode"]!="matched":
            return dict(tick=self.param_groups[0]["tick"])
        a,b,c,d,e,f,h,n=self.checks.tolist()
        return dict(tick=self.param_groups[0]["tick"],length=a/max(1e-80,b),slope=c/max(1e-80,d),
                    difference_sq=e,intervention_sq=f,degenerate=int(h),active=int(n))


def make(params,arm,plan):
    if arm==plan["primary"]:
        return candidate(params,arm,plan)
    return Control(params,arm,plan)
