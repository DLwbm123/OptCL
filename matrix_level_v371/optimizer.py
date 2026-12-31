"""Restrict a historical right-side correction to moves with matched realized slope and length."""
import math
import torch
from matrix_probe_v364.optimizer import WindowStep, normalized, proposal
from matrix_window_v363.optimizer import merge


def dot(x,y):
    return (x*y).sum(dim=(-2,-1),keepdim=True)


def norm(x):
    return torch.linalg.vector_norm(x,dim=(-2,-1),keepdim=True)


def rotate(base,free,g):
    """Nearest step to free on the intersection of a sphere and an affine plane."""
    u=g/norm(g).clamp_min(1e-30)
    center=dot(u,base)*u
    radius=norm(base-center)
    tangent=free-dot(u,free)*u
    n=norm(tangent)
    degenerate=(n<=1.e-6*norm(free)) | (radius<=1.e-6*norm(base)) | (norm(g)<=1.e-25)
    y=center+(radius/n.clamp_min(1.e-30))*tangent
    return torch.where(degenerate,base,y),degenerate


def apply(w,raw,g,q,target,h,anchor,match,log):
    """Return next parameter values, not deltas to be rounded a second time."""
    initial=w+raw
    base=initial-w
    gap=(initial@q-target) if anchor else (base@q)
    grad=(gap*h[:,None])@q.mT
    free=base-grad
    if match:
        chosen,deg=rotate(base,free,g)
        trial=w+chosen
    else:
        trial=w+free
        deg=torch.zeros_like(h[:,0,None,None],dtype=torch.bool)
    dx=trial-w
    delta=dx-base
    size=norm(base)
    active=(size>1.e-25)&(norm(g)>1.e-25)
    lenerr=(norm(dx)-size).abs()/size.clamp_min(1.e-25)
    slope=dot(delta,g).abs()/(norm(g)*size).clamp_min(1.e-30)
    bound=dot(grad+.5*delta,delta)
    keep=active
    if match:
        keep=active & ~deg & (lenerr<1.e-3) & (slope<1.e-3) & (bound<=0)
    out=torch.where(keep,trial,initial)
    if log is not None:
        d2=dot(delta,delta)
        def selected(v):
            return torch.where(keep,v,0.)
        row=torch.cat([active.float(),(keep & (d2>0)).float(),(active&~keep).float(),
                       size.square(),selected(d2),dot(grad,grad),selected(bound)],dim=1)
        log[0].add_(row.squeeze(-1).double().sum(0))
        errors=torch.cat([selected(lenerr),selected(slope)],dim=1)
        log[1].copy_(torch.maximum(log[1],errors.squeeze(-1).amax(0)))
    return out


class LevelStep(WindowStep):
    """Preserve the base optimizer's one-step geometry without task metadata."""

    def __init__(self,params,lr=.1,*,anchor=False,match=True,strength=1.,diagnostics=False):
        super().__init__(params,lr=lr,lazy=1,strength=strength)
        self.param_groups[0].update(anchor=anchor,match=match)
        self.diagnostics=diagnostics
        self.readings=None

    def _prepare(self):
        super()._prepare()
        if not self.layout:
            raise ValueError("a dense matrix is required")
        if self.diagnostics:
            p=self.layout[0][0][0]
            self.readings=(p.new_zeros(7,dtype=torch.float64),p.new_zeros(2))

    def report(self):
        sums,err=self.readings
        assert torch.isfinite(sums).all() and torch.isfinite(err).all()
        r=dict(zip(("active","changed","fallback","base_sq","delta_sq","unrestricted_sq","upper"),sums.tolist()))
        r.update(length_error=err[0].item(),slope_error=err[1].item())
        if self.param_groups[0]["match"]:
            assert max(err.tolist())<1e-3 and r["upper"]<=0
        return r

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
            valid=(g!=0).any(dim=(1,2),keepdim=True)
            if t>40 and lr and cfg["strength"]:
                w=torch.stack([p.flatten(1)for p in ps])
                result=apply(w,torch.where(valid,x,0.),g,state["basis"],state["target"],
                             state["reduction"],cfg["anchor"],cfg["match"],self.readings)
                values=[u.reshape_as(p)for p,u in zip(ps,result.unbind(),strict=True)]
                if hasattr(torch,"_foreach_copy_"):
                    torch._foreach_copy_(ps,values)
                else:
                    for p,u in zip(ps,values,strict=True):
                        p.copy_(u)
            elif lr:
                x=torch.where(valid,x,0.)
                torch._foreach_add_(ps,[u.reshape_as(p)for p,u in zip(ps,x.unbind(),strict=True)])
            if t%20 == 0:
                if "pending" in state:
                    e,y = state.pop("pending")
                    # Reuse the joint thin factor solver with a rectangular incoming factor.
                    q,target,ev = merge(state["basis"],state["target"],
                            state["energy"].double(),e,y,
                            torch.ones(b,e.size(2),dtype=torch.double,device=g.device))
                    state.update(basis=q.float(),target=target.float(),energy=ev.float())
                    rho = (ev/ev[:,:1].clamp_min(1e-30)).float()
                    state["reduction"] = 1.-(1.+cfg["strength"]*rho).pow(-cfg["lazy"])
                e = state.pop("rows")
                current = torch.stack([p.flatten(1) for p in ps])
                state["pending"] = (e,current@e)
        cfg["tick"] = t



def make(params,arm,plan):
    assert arm in ("level","increment","memory","origin")
    return LevelStep(params,lr=plan["lr_matrix"],anchor=arm in ("memory","origin"),
                     match=arm in ("level","memory"),diagnostics=True)
