"""Build current protected subspaces from energy and actual signed matrix motion."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"transfer_matrix_v167b"))
from plane import setup, base, Plane, Step, factors, run
from matrix import sq, tr, norm


def make_columns(arm,energy,extra,net,scrambled):
    if arm=="oblique":
        return energy
    if arm=="path_only":
        return net
    second = {"path":net,"length_current":net,"scrambled":scrambled,"energy16":extra}[arm]
    # Equal column scales improve QR conditioning without changing the column space.
    def unit(x):
        return x/x.norm(dim=-2,keepdim=True).clamp_min(1e-25)
    return torch.cat((unit(energy),unit(second)),-1)


class PathRule(Plane):
    def __init__(self,name,cfg,basis,seed,net):
        super().__init__(name,cfg,basis,seed,net)
        self.left = []
        self.gen = torch.Generator(device="cuda").manual_seed(seed+cfg["velocity_seed"])
        right = torch.Generator(device="cuda").manual_seed(seed+cfg["extra_seed"])
        self.second = [torch.randn(v.shape,device=v.device,generator=right) for v in self.v]
        self.extra,self.net_movement,self.scrambled = [[torch.zeros_like(v) for v in self.v] for _ in range(3)]
        gen = torch.Generator().manual_seed(seed+cfg["sign_seed"])
        n = cfg["window"]
        self.signs = [1 if t<n//2 else -1 for t in torch.randperm(n,generator=gen).tolist()]
        self.index = 0
        self.coverage = []

    def prepare(self,parts):
        super().prepare(parts)
        self.left = [torch.randn(d.shape,device=d.device,generator=self.gen) for d in self.debt]

    def constrain(self,i,g,x,weights,memory):
        if not self.ready:
            self.extra[i].add_((tr(x)@(x@self.second[i]))/sq(x).clamp_min(1e-25))
        return super().constrain(i,g,x,weights,memory)

    def update(self,i,delta,memory):
        if not self.ready:
            z = tr(delta)@self.left[i]
            self.net_movement[i].add_(z)
            self.scrambled[i].add_(z,alpha=self.signs[self.index])
            if i==len(self.v)-1:
                self.index+=1
        super().update(i,delta,memory)

    def finish(self):
        assert self.index==self.cfg["window"] and not self.ready
        self.c,self.params = [],[]
        for i,v in enumerate(self.v):
            net = self.net_movement[i]
            k = make_columns(self.name,self.sketch[i],self.extra[i],net,self.scrambled[i])
            c,r = torch.linalg.qr(k)
            diag = r.diagonal(dim1=-2,dim2=-1).abs()
            assert (diag.amin(-1)>1e-7*diag.amax(-1)).all()
            self.c.append(c)
            self.coverage.append((sq(tr(c)@net)/sq(net).clamp_min(1e-24)).flatten())
            self.overlap.append((sq(tr(c)@v)/v.size(-1)).flatten())
            self.params.append(factors(v,c,self.cfg["lambda"]))
        del self.sketch,self.probes,self.left,self.second,self.net_movement,self.scrambled,self.extra
        self.ready = True

    def summary(self):
        result = super().summary()
        actual = torch.cat(self.coverage)
        assert torch.isfinite(actual).all() and actual.max()<1+1e-4
        if self.arm in ("path","length_current","path_only"):
            assert actual.min()>1-1e-4
        for k,idx in (("persistent",slice(0,-1)),("fresh",slice(-1,None))):
            result[k].update(sketch_coverage=actual[idx].mean().item(),current_rank=self.c[-1].size(-1))
        result["basis_bytes"] = sum(x.numel()*x.element_size() for x in self.c+[z for pair in self.params for z in pair])
        return result
