"""Self-contained Euclidean response optimizer evaluated as v372 identity.

Use dense FP32 parameters on one device, with at least one matrix parameter.
Compute all gradients outside the optimizer. No boundary method is required.
One optimizer owns one fixed group. State includes partial windows.
"""
import math
import torch


def normalized(z):
    return z / torch.linalg.vector_norm(z,dim=(-2,-1),keepdim=True).clamp_min(1e-20)


def merge(q, t, e, v, wv, weight):
    """Return a common top-k approximation to S=UU' and Y=CU'.

    U contains old and incoming directions scaled by sqrt(evidence);
    C carries their corresponding target responses with the same scaling.
    """
    factors = (e.clamp_min(0).sqrt()[:, None], weight.clamp_min(0).sqrt()[:, None])
    def join(left, right):
        return torch.cat([left.double()*factors[0], right.double()*factors[1]], dim=-1)
    u = join(q, v)
    c = join(t, wv)
    values, rotation = torch.linalg.eigh(u.mT @ u)
    k = e.size(-1)
    values = values[:, -k:].flip(-1).clamp_min(0)
    valid = values > values[:, :1]*1e-6
    values = values*valid
    inv = valid / values.clamp_min(1e-60).sqrt()
    transform = rotation[:, :, -k:].flip(-1)*inv[:, None]
    return u @ transform, c @ transform, values


def invert(k):
    """Eight-term Neumann polynomial via repeated squaring."""
    i=torch.eye(k.size(-1),device=k.device,dtype=k.dtype)
    square=k@k
    return ((i-k)@(i+square))@(i+square@square)


def correct(w,q,t,h):
    # Keep the same inverse and multiplication order as the evaluated solver.
    root=(h/(1.-h))[:,None].sqrt()
    b=q*root
    inv=invert(b.mT@b)
    return w-(((w@q-t)*root)@inv)@b.mT


class ResponseAdam(torch.optim.Adam):
    """Standard Adam proposal followed by low-rank periodic response correction."""

    def __init__(self,params,lr=5.e-5,*,seed=0):
        super().__init__(params,lr=lr)
        if len(self.param_groups)!=1:
            raise ValueError("one fixed parameter group required")
        self.param_groups[0].update(gain=.05395185521001596,seed=seed,tick=0)
        self.layout=None

    def load_state_dict(self,state_dict):
        groups=state_dict["param_groups"]
        if len(groups)!=1 or groups[0].get("mode","identity")!="identity" or "tick" not in groups[0]:
            raise ValueError("expected a Euclidean response optimizer state")
        super().load_state_dict(state_dict)
        self.layout=None

    def _prepare(self):
        tensors=self.param_groups[0]["params"]
        if len({p.device for p in tensors})!=1:
            raise ValueError("one device required")
        layout={}
        for p in tensors:
            if p.ndim>=2:
                layout.setdefault(p.flatten(1).shape,[]).append(p)
        if not layout:
            raise ValueError("no matrix parameters")
        self.layout=list(layout.values())

    @torch.no_grad()
    def step(self,closure=None):
        if closure is not None:
            raise ValueError("compute gradients before step")
        if len(self.param_groups)!=1:
            raise ValueError("one fixed parameter group required")
        if self.layout is None:
            self._prepare()
        group=self.param_groups[0]
        if any(p.grad is None or p.grad.layout!=torch.strided or p.dtype!=torch.float32
               for p in group["params"]):
            raise ValueError("requires FP32 parameters and a dense gradient for every parameter")
        super().step()
        tick=group["tick"]+1
        group["tick"]=tick
        sample=(tick-1)%10==0
        refresh=tick%20==0
        apply=tick>40 and tick%5==0 and group["lr"]>0 and group["gain"]>0
        if not (sample or refresh or apply):
            return
        for j,ps in enumerate(self.layout):
            p=ps[0]
            s=self.state[p]
            m,n=p.flatten(1).shape
            size=len(ps)
            if "basis" not in s:
                s.update(basis=p.new_zeros(size,n,32),energy=p.new_zeros(size,32),
                         target=p.new_zeros(size,m,32))
            if sample:
                g=torch.stack([v.grad.flatten(1)for v in ps])
                width=min(8,m)
                rng=torch.Generator(device=p.device)
                rng.manual_seed(group["seed"]+j*1000003+tick-1)
                om=torch.randn(size,m,width,generator=rng,device=p.device,dtype=p.dtype)
                factor=normalized(g).mT@(om/math.sqrt(width))
                s["rows"]=torch.cat([s["rows"],factor],2) if "rows" in s else factor
            if not (apply or refresh):
                continue
            w=torch.stack([v.flatten(1)for v in ps])
            if apply:
                w=correct(w,s["basis"],s["target"],s["shrink"])
                for v,u in zip(ps,w.unbind(),strict=True):
                    v.copy_(u.reshape_as(v))
            if refresh:
                if "pending" in s:
                    e,y=s.pop("pending")
                    q,t,ev=merge(s["basis"],s["target"],s["energy"].double(),e,y,
                                 torch.ones(size,e.size(2),dtype=torch.double,device=p.device))
                    s.update(basis=q.float(),target=t.float(),energy=ev.float())
                    rho=(ev/ev[:,:1].clamp_min(1e-30)).float()
                    s["shrink"]=group["gain"]*(1.-(1.+rho).pow(-5))
                incoming=s.pop("rows")
                s["pending"]=(incoming,w@incoming)
