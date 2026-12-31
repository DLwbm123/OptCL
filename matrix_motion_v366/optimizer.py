"""A finite allowance for motion along one recently observed response displacement."""
import math
import torch

from matrix_probe_v364.optimizer import WindowStep, proposal, normalized
from matrix_window_v363.optimizer import merge


def dot(x,y):
    return (x*y).sum((1,2),keepdim=True)


def solve(u,t,v,r,cap=4.,mode="segment"):
    """Solve one scalar per matrix, sharing that scalar across the right basis."""
    c0=(u-t)*r
    w=v*r
    numer=dot(c0,v)
    denom=dot(w,v)
    if mode=="reverse":
        amount=(numer/denom.clamp_min(1e-30)).clamp(-cap,0.)
    else:
        amount=(numer/denom.clamp_min(1e-30)).clamp(0.,cap)
    moved=c0-w*amount
    if mode=="length":
        # A within-state counterfactual. Match the response correction norm.
        factor=(dot(moved,moved)/dot(c0,c0).clamp_min(1e-30)).sqrt()
        actual=factor*c0
    elif mode=="quadrature":
        h=(1.-r).clamp_min(0.).pow(.2)
        hbar=(h+h.square()+h.pow(3)+h.pow(4)+h.pow(5))*.2
        actual=c0-(hbar-(1.-r))*v
    elif mode in ("segment","reverse"):
        actual=moved
    else:
        raise ValueError(mode)
    return actual,c0,numer,amount


class SegmentStep(WindowStep):
    """Same proposal and delayed measurements as the pilot. Continuous global clock."""

    def __init__(self,params,lr=.1,*,cap=4.,mode="segment",restart=False,diagnostics=False):
        if not math.isfinite(cap) or cap<0:
            raise ValueError("finite nonnegative cap required")
        super().__init__(params,lr=lr)
        self.param_groups[0].update(cap=cap,mode=mode,restart=restart)
        self.diagnostics=diagnostics

    def collect(self,s,c,c0,numer,amount,v,cap):
        energy=dot(c,c)
        counter=dot(c0,c0)
        row=torch.cat([torch.ones_like(numer),(numer>0).float(),(amount.abs()>=cap).float(),
                       amount, counter,energy,numer.clamp_min(0),dot(c,v).clamp_min(0),
                       dot(v,v),dot(c-c0,c-c0)],dim=-1).sum((0,1))
        if "summary" not in s:
            s["summary"]=torch.zeros_like(row,dtype=torch.double)
        s["summary"].add_(row)

    def report(self):
        sums=[s["summary"] for s in self.state.values() if "summary" in s]
        if not sums:
            return {}
        total=torch.stack(sums).sum(0)
        assert torch.isfinite(total).all()
        return dict(zip(("events","opposing","saturated","sum_amount","original_sq",
                         "applied_sq","opposing_work","remaining_work","motion_sq","change_sq"),
                        total.tolist(),strict=True))

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("provide accumulated gradients only")
        if self.layout is None:
            self._prepare()
        cfg = self.param_groups[0]
        lr = cfg["lr"]
        if lr < 0 or not math.isfinite(lr):
            raise ValueError("invalid learning rate")
        if any(p.grad is None or p.grad.layout != torch.strided
               for ps,_ in self.layout for p in ps):
            raise ValueError("fixed dense matrix gradients required")
        t = cfg["tick"]+1
        vectors, factor = self.vectors
        active = [p for p in vectors if p.grad is not None]
        if active and lr:
            torch._foreach_add_(active,torch._foreach_mul([p.grad for p in active],
                                -.6823278038280193*.25*lr*factor))
        for i,(ps,scale) in enumerate(self.layout):
            state = self.state[ps[0]]
            g = torch.stack([p.grad.flatten(1) for p in ps])
            b,m,n = g.shape
            if (t-1)%10 == 0:
                width = min(8,m)
                gen = torch.Generator(device=g.device)
                gen.manual_seed(cfg["seed"]+i*1000003+t-1)
                omega = torch.randn(b,m,width,generator=gen,device=g.device,dtype=g.dtype)
                e = normalized(g).mT @ (omega/math.sqrt(width))
                state["rows"] = torch.cat([state["rows"],e],2) if "rows" in state else e
            state["momentum"].lerp_(g,1.-.85)
            x = proposal(torch.lerp(g,state["momentum"],.85),4)
            x = x * (scale*(-lr*.0035*math.sqrt(m*n)))
            if t > 40 and t%cfg["lazy"] == 0:
                w = torch.stack([p.flatten(1) for p in ps])
                q = state["basis"]
                u = (w+x) @ q
                v = u - state["origin"]
                c,c0,numer,amount = solve(u,state["target"],v,state["reduction"][:,None],
                                         cfg["cap"],cfg["mode"])
                if self.diagnostics:
                    self.collect(state,c,c0,numer,amount,v,cfg["cap"])
                x = x - c @ q.mT
            if lr:
                x = torch.where((g!=0).any(dim=(1,2),keepdim=True),x,0.)
                torch._foreach_add_(ps,[u.reshape_as(p) for p,u in zip(ps,x.unbind())])
            if t%20 == 0:
                if "pending" in state:
                    e,y = state.pop("pending")
                    # Reuse the joint thin factor solver with a rectangular incoming factor.
                    q,target,ev = merge(state["basis"],state.get("entry",state["target"]),
                            state["energy"].double(),e,y,
                            torch.ones(b,e.size(2),dtype=torch.double,device=g.device))
                    state.update(basis=q.float(),target=target.float(),energy=ev.float())
                    rho = (ev/ev[:,:1].clamp_min(1e-30)).float()
                    state["reduction"] = 1.-(1.+cfg["strength"]*rho).pow(-cfg["lazy"])
                e = state.pop("rows")
                current = torch.stack([p.flatten(1) for p in ps])
                state["pending"] = (e,current@e)
            if t >= 40 and t % 5 == 0:
                # Cache actual post-write coordinates in the basis used NEXT.
                if t % 20 != 0:
                    current = torch.stack([p.flatten(1) for p in ps])
                state["origin"] = current @ state["basis"]
                if cfg["restart"] and t % 20 == 0:
                    state["entry"] = state["origin"]
        cfg["tick"] = t



def make(parameters, rule, plan):
    if rule in ("small","weak"):
        return WindowStep(parameters,lr=plan["lr_matrix"],strength=.1 if rule=="small" else .3)
    assert rule in ("segment","length","quadrature")
    return SegmentStep(parameters,lr=plan["lr_matrix"],cap=plan["cap"],mode=rule,diagnostics=True)
