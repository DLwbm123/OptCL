"""Constrain cumulative historical response in the orthogonal complement of current action."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"transfer_matrix_v167"))
from run import Action, ConstrainedStep, base, setup, run
from allocation import random_plane
from matrix import dot, norm, sq, tr
from motion import solve


def factors(v, c, strength):
    b = v - c@(tr(c)@v)
    eye = torch.eye(v.size(-1),device=v.device,dtype=v.dtype)
    a = torch.linalg.solve(eye+strength*(tr(b)@b),strength*tr(b))
    return b, tr(a).contiguous()


def solve_both(g,x,v,d,c,b,a,cap):
    r = d+x@v
    gc,gb,ga = g@c,g@b,g@a
    orth = g - gc@tr(c)
    den = sq(orth)-dot(gb,ga)
    q = dot(ga,r)/den.clamp_min(1e-25)
    z = q*orth - (r+q*gb)@tr(a)
    valid = (den>1e-6*sq(g)) & (den>1e-23) & (norm(x)>1e-23)
    ratio = norm(z)/norm(x).clamp_min(1e-25)
    z = torch.where(valid,z*(cap/ratio.clamp_min(cap)),torch.zeros_like(z))
    return z,r,ratio


class Plane(Action):
    def __init__(self,name,cfg,basis,seed,net):
        super().__init__(name,cfg,basis,seed,net)
        self.ready = False
        self.seed = seed
        gen = torch.Generator(device="cuda").manual_seed(seed+cfg["current_seed"])
        self.probes = [torch.randn(v.shape,device=v.device,generator=gen) for v in self.v]
        self.sketch = [torch.zeros_like(v) for v in self.v]
        self.err = [torch.zeros((*v.shape[:-2],1,2),device=v.device) for v in self.v]
        self.overlap = []

    def prepare(self,parts):
        super().prepare(parts)
        if self.arm=="oblique_initial":
            self.debt[-1].zero_()

    def finish(self):
        assert not self.ready
        current = []
        for z in self.sketch:
            q,r = torch.linalg.qr(z)
            s = r.diagonal(dim1=-2,dim2=-1).abs()
            assert (s.amin(-1)>1e-7*s.amax(-1)).all()
            current.append(q)
        self.c = random_plane(current,self.seed+self.cfg["random_seed"]) if self.arm=="random_current" else current
        self.params = []
        for v,c in zip(self.v,self.c):
            self.overlap.append((sq(tr(c)@v)/v.size(-1)).flatten())
            self.params.append(factors(v,c,self.cfg["lambda"]))
        del self.sketch,self.probes
        self.ready = True

    def constrain(self,i,g,x,weights,memory):
        if not self.ready:
            self.sketch[i].add_((tr(x)@(x@self.probes[i]))/sq(x).clamp_min(1e-25))
            return x
        v,d,c = self.v[i],self.debt[i],self.c[i]
        if self.arm=="delay":
            z,r,ratio,_ = solve(g,x,v,d,self.cfg["lambda"],self.cfg["cap"])
        else:
            z,r,ratio = solve_both(g,x,v,d,c,*self.params[i],self.cfg["cap"])
        size = norm(x).clamp_min(1e-25)
        if self.arm=="oblique_shared" and memory is None:
            z = torch.zeros_like(x)
        proposal = x+z
        if self.arm=="length_current":
            proposal = x*(norm(proposal)/size)
        change = proposal-x
        after = r+change@v
        error = dot(g,change).abs()/dot(g,x).abs().clamp_min(1e-19)
        inc = torch.relu(sq(after)-sq(r))/(sq(r)+1e-12)
        values = [norm(change)/size,(ratio>self.cfg["cap"]).float(),norm(proposal)/size,
                  sq(r),sq(after),sq(change),error,inc,(dot(d,x@v)<0.).float()]
        row = torch.cat(values,dim=-1).double()
        self.stats[i][...,:6].add_(row[...,:6])
        self.stats[i][...,6:8].copy_(torch.maximum(self.stats[i][...,6:8],row[...,6:8]))
        self.stats[i][...,8:].add_(row[...,8:])
        e = torch.cat([norm(change@c)/size,norm(x@c)/size],dim=-1)
        self.err[i].copy_(torch.maximum(self.err[i],e))
        return proposal

    def summary(self):
        original = self.arm
        if original=="length_current":
            self.arm = "length"
        count = self.cfg["steps"][1]
        for z in self.stats:
            z[...,:6].mul_(count/(count-self.cfg["window"]))
            z[...,8:].mul_(count/(count-self.cfg["window"]))
        result = super().summary()
        self.arm = original
        o = torch.cat(self.overlap)
        err = torch.cat([v.reshape(-1,2) for v in self.err])
        assert self.ready and torch.isfinite(err).all() and len(o)==21
        if original not in ("length_current","delay"):
            assert err[:,0].max()<1e-4
        for k,idx in (("persistent",slice(0,-1)),("fresh",slice(-1,None))):
            result[k].update(overlap=o[idx].mean().item(),
                             max_current_error=err[idx,0].max().item(),
                             max_current_fraction=err[idx,1].max().item())
        result["basis_bytes"] = sum(u.numel()*u.element_size() for u in self.c)*3
        return result


class Step(ConstrainedStep):
    @torch.no_grad()
    def step(self):
        w = self.rule.cfg["window"]
        if len(self.rows)<w+5:
            self.rows.append(self.kernel())
            if len(self.rows)==w:
                self.rule.finish()
        else:
            super().step()
