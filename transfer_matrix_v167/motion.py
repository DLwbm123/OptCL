"""Cumulative action on a historical right subspace. All blocks use the same solve."""
import torch
from allocation import Allocation, random_plane
from matrix import dot, norm, sq, tr
from engine import MatrixStep


def solve(g, x, v, debt, strength, cap):
    """Return a capped correction in the tangent plane of the current loss."""
    a = strength / (1.0 + strength)
    gv = g @ v
    residual = debt + x @ v
    gg = sq(g)
    den = (gg - a*sq(gv)).clamp_min(1e-25)
    q = dot(gv, residual)/den
    raw = a*(q*g - (residual + (a*q)*gv) @ tr(v))
    size = norm(x)
    ratio = norm(raw)/size.clamp_min(1e-25)
    scale = torch.where((gg>1e-23) & (size>1e-23), cap/ratio.clamp_min(cap), 0.)
    return scale*raw, residual, ratio, scale


class Action:
    """State follows the increment actually stored by the floating-point write."""
    def __init__(self, name, cfg, basis, seed, net):
        self.name = name
        self.base = Allocation("adaptive",cfg,basis)
        self.v = random_plane(basis, seed + cfg["random_seed"]) if name == "random" else basis
        self.cfg = cfg
        self.debt, self.stats = [], []
        self.initial = net.fc.weight[-10:].detach().clone()
        self.arm = name
        self._setup = False

    @torch.no_grad()
    def prepare(self, parts):
        assert not self._setup
        for i,v in enumerate(self.v):
            if i == len(parts):
                d = self.initial @ v
                if self.arm == "initial":
                    d.zero_()
            else:
                d = v.new_zeros((*v.shape[:-2],min(parts[i][0].size(0),parts[i][0][0].numel()),v.size(-1)))
            self.debt.append(d)
            self.stats.append(v.new_zeros((*v.shape[:-2],1,9),dtype=torch.float64))
        del self.initial
        self._setup = True

    def __call__(self, i, g, b, h, weights, memory):
        return self.base(i,g,b,h,weights,memory)

    def constrain(self, i, g, x, weights, memory):
        v,d = self.v[i],self.debt[i]
        if self.arm=="adaptive":
            return x
        active = not ((self.arm=="fresh" and memory is not None)
                      or (self.arm=="shared" and memory is None))
        start = torch.zeros_like(d) if self.arm=="instant" else d
        z, residual, ratio, scale = solve(g,x,v,start,self.cfg["lambda"],self.cfg["cap"])
        if not active:
            z = torch.zeros_like(z)
        size = norm(x).clamp_min(1e-25)
        proposal = x+z
        if self.arm=="length":
            proposal = x*(norm(proposal)/size)
        change = proposal-x
        delta = change@v
        after = residual+delta
        error = dot(g,change).abs()/dot(g,x).abs().clamp_min(1e-19)
        values = [norm(change)/size,(ratio>self.cfg["cap"]).float(),norm(proposal)/size,
                  sq(residual),sq(after),sq(change),error,
                  torch.relu(sq(after)-sq(residual))/(sq(residual)+1e-12),
                  (dot(d,x@v)<0.).float()]
        row = torch.cat(values,dim=-1).double()
        self.stats[i][...,:6].add_(row[...,:6])
        self.stats[i][...,6:8].copy_(torch.maximum(self.stats[i][...,6:8],row[...,6:8]))
        self.stats[i][...,8:].add_(row[...,8:])
        return proposal

    def update(self, i, delta, memory):
        if self.arm != "adaptive":
            self.debt[i].add_(delta @ self.v[i])

    def summary(self):
        if self.arm == "adaptive":
            return {}
        raw = torch.cat([s.reshape(-1,9) for s in self.stats])
        assert raw.shape == (21,9) and torch.isfinite(raw).all()
        n = self.cfg["steps"][1]
        debt = torch.cat([sq(d).reshape(-1) for d in self.debt])
        result = dict(state_bytes=sum(d.numel()*d.element_size() for d in self.debt))
        for label,ids in (("persistent",slice(0,-1)),("fresh",slice(-1,None))):
            z = raw[ids]
            a,b,c,d,e,f,_,_,r = (z.mean(0)/n).tolist()
            err,inc = z[:,6:8].amax(0).tolist()
            if self.arm!="length":
                assert err<1e-4 and inc<1e-4 and a<=self.cfg["cap"]+1e-5
            result[label] = dict(relative_change=a,cap_pressure=b,norm_ratio=c,
                                 risk_before=d,risk_after=e,change_sq=f,
                                 progress_error=err,max_increase=inc,repair_fraction=r,
                                 final_projected_sq=debt[ids].sum().item())
        return result


class ConstrainedStep(MatrixStep):
    def __init__(self, net, seed, memory, rule):
        super().__init__(net,seed,memory,rule)
        rule.prepare(self.parts)

    def block(self, i, g, weights, memory):
        x, diag = super().block(i,g,weights,memory)
        return self.rule.constrain(i,g,x,weights,memory), diag
