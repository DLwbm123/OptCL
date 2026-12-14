"""Directional motion sketches and an equal-progress interpolation. No labels."""
import torch
from matrix import tr, dot, norm, sq
from rule import spread


def mixture(b, s, t):
    return b+t*(s-b)


def pressure(b, basis):
    n,r = basis.shape[-2:]
    energy = sq(b@basis) / sq(b).clamp_min(1e-25)
    return energy*(n/r)


class Inputs:
    """A fixed random range finder over past normalized matrix motions."""
    def __init__(self, kernel, count, seed, cfg):
        self.kernel, self.count, self.cfg = kernel, count, cfg
        self.gen = torch.Generator(device="cuda").manual_seed(seed+cfg["omega_seed"])
        self.parts, self.entries, self.calls = [], [], 0

    def __call__(self, g, lr):
        b, h, bound = self.kernel(g,lr)
        s, active = spread(g,b,self.cfg["rho"])
        m = mixture(b,s,.5)
        i = self.calls % self.count
        if self.calls < self.count:
            omega = torch.randn(*m.shape[:-2],m.shape[-1],self.cfg["rank"],
                                device=m.device,dtype=m.dtype,generator=self.gen)
            self.parts.append((omega,torch.zeros_like(omega)))
        omega, accum = self.parts[i]
        accum.add_((tr(m)@(m@omega))/sq(m).clamp_min(1e-25))
        self.calls += 1
        rel = dot(g,m-b).abs()/dot(g,b).abs().clamp_min(1e-19)
        self.entries.append(torch.cat([rel,norm(m)/norm(b).clamp_min(1e-25),active.float()],-1).reshape(-1,3))
        return m,h,bound

    def finish(self):
        assert self.calls == self.cfg["steps"][0]*self.count
        rows = torch.cat(self.entries)
        assert len(rows) == 21*self.cfg["steps"][0] and torch.isfinite(rows).all()
        e,ratio,on = rows.unbind(1)
        assert e.max() < 1e-4
        basis = []
        for _, z in self.parts:
            v,r = torch.linalg.qr(z)
            diag = r.diagonal(dim1=-2,dim2=-1).abs()
            assert (diag.min(-1).values > 1e-7*diag.max(-1).values).all()
            basis.append(v)
        return basis,dict(max_error=e.max().item(),norm_ratio=ratio.mean().item(),
                          active=on.mean().item(),count=len(rows))


def random_plane(basis, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.linalg.qr(torch.randn(v.shape,generator=gen,device=v.device,dtype=v.dtype))[0]
            for v in basis]


class Allocation:
    def __init__(self, name, cfg, basis, means=None):
        self.name, self.cfg, self.basis, self.means = name, cfg, basis, means
        self.total = [torch.zeros((*v.shape[:-2],1,6),device=v.device,dtype=torch.float64)
                      for v in basis]

    def __call__(self, i, g, b, h, weights, memory):
        s, active = spread(g,b,self.cfg["rho"])
        v = self.basis[i]
        raw = pressure(b,v)
        p = raw.clamp_min(1.)
        t = p/(1+p)
        if self.name == "half":
            t = torch.full_like(t,.5)
        elif self.name == "late":
            t = torch.ones_like(t)
        elif self.name == "matched":
            t = self.means[i]
        else:
            assert self.name in ("adaptive","random","no_turn")
        m = mixture(b,s,t)
        # Signed fraction of local progress allocated to the input span.
        # The random arm records its own random span instead of the fitted historical one.
        gv = g@v
        gb = dot(g,b).clamp_max(-1e-19)
        self.total[i].add_(torch.cat([raw,t,t.square(),(raw>1).float(),
                                      dot(gv,b@v)/gb,dot(gv,m@v)/gb],-1).double())
        return m, h, active

    def update(self, i, delta, memory):
        pass

    def mean_t(self):
        return [(v[...,1:2]/self.cfg["steps"][1]).float() for v in self.total]

    def summary(self):
        z = torch.cat([v.reshape(-1,6) for v in self.total])/self.cfg["steps"][1]
        assert z.shape == (21,6) and torch.isfinite(z).all()
        assert (z[:,1] >= .5-1e-6).all() and (z[:,1] <= 1+1e-6).all()
        info = []
        for j, (a,t,q,f,b,m) in enumerate(z.tolist()):
            info.append(dict(index=j,ratio=a,t=t,t_sd=max(0,q-t*t)**.5,
                             above=f,progress_before=b,progress_after=m))
        return info
