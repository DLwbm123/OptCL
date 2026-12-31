"""Fixed-set, single-device, dense gradient research optimizer for the short pilot."""
import math
import torch
from matrix_split_v230.optimizer import structure
from matrix_window_v363.optimizer import merge


def normalized(z):
    return z / torch.linalg.vector_norm(z,dim=(-2,-1),keepdim=True).clamp_min(1e-20)


def proposal(z, count):
    transpose = z.size(-2) > z.size(-1)
    x = normalized(z.mT if transpose else z)
    for _ in range(count):
        x = 1.5*x - .5*(x@x.mT)@x
    return normalized(x.mT if transpose else x)


class WindowStep(torch.optim.Optimizer):
    """Five-step endpoint correction; the clock and pending factors are checkpointed."""
    def __init__(self, params, lr=.1, *, strength=1., seed=0, lazy=5):
        if lazy < 1 or 20 % lazy or lr < 0 or strength < 0:
            raise ValueError("invalid schedule")
        super().__init__(params, dict(lr=lr, strength=strength, seed=seed,
                                     lazy=lazy, tick=0))
        if len(self.param_groups)!=1:
            raise ValueError("the pilot requires a single parameter group")
        self.layout = None

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.layout = None

    def _prepare(self):
        groups, scalars, scores = {}, [], []
        for p in self.param_groups[0]["params"]:
            if p.ndim < 2:
                scalars.append(p)
                continue
            w = p.flatten(1)
            if "score" not in self.state[p]:
                self.state[p]["score"] = structure(w)
            scores.append(self.state[p]["score"])
            groups.setdefault(w.shape, []).append(p)
        factor = float((1+80*torch.stack(scores).median()).reciprocal()) if scores else 1.
        self.vectors = scalars, factor
        self.layout = []
        for (m,n), ps in groups.items():
            st = self.state[ps[0]]
            if "momentum" not in st:
                zero = ps[0].new_zeros
                st.update(momentum=zero(len(ps),m,n), basis=zero(len(ps),n,32),
                          target=zero(len(ps),m,32), energy=zero(len(ps),32))
            scale = torch.stack([(1.+80*self.state[p]["score"]).reciprocal() for p in ps])
            self.layout.append((ps, scale[:,None,None]))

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
                correction = ((w+x)@q-state["target"])*state["reduction"][:,None]
                x = x - correction@q.mT
            if lr:
                x = torch.where((g!=0).any(dim=(1,2),keepdim=True),x,0.)
                torch._foreach_add_(ps,[u.reshape_as(p) for p,u in zip(ps,x.unbind())])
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


def gram_error(opt):
    errors = []
    for s in opt.state.values():
        if "basis" in s or "Q" in s:
            q = s.get("basis",s.get("Q"))
            d = s.get("energy",s.get("e"))
            errors.append((q.mT@q-torch.diag_embed((d>0).float())).abs().max())
    return torch.stack(errors).max().item()
