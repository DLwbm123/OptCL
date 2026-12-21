"""Use two disjoint streams of aggregate gradient moments, without examples."""
from pathlib import Path
import sys
import math
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_split_v230.optimizer import SplitMetric,unit


def random_pair(p,d,k,generator):
    omega = torch.randn((2,d,min(d,k)),device=p.device,dtype=p.dtype,generator=generator)
    return omega,torch.zeros_like(omega)


def update(g,pair,odd):
    omega,buf = pair
    test = torch.lerp(omega[0],omega[1],odd)
    y = g@(g.T@test)
    buf[0].add_(y*(1.-odd))
    buf[1].add_(y*odd)


def nystrom(omega,y):
    """Return U and s such that U diag(s^2) U^T is the truncated Nyström estimate."""
    omega,y = omega.double(),y.double()
    gram = omega.T@y
    e,v = torch.linalg.eigh(.5*(gram+gram.T))
    active = e>(1.e-6*e[-1].abs()).clamp_min(1.e-18)
    f = y@(v*torch.where(active,e.clamp_min(1.e-30).rsqrt(),0.))
    u,s,_ = torch.linalg.svd(f,full_matrices=False)
    return u,s


def support(a,b,ridge):
    """A^1/2 B^1/2 (B+rho I)^-1/2 in thin coordinates."""
    u,s = a
    v,t = b
    gain = t/(t.square()+ridge/v.size(0)).sqrt()
    return (u*s)@((u.T@v)*gain)


def consensus(pair,mass,old,k,ridge):
    omega,buf = pair
    a,b = (nystrom(omega[j],buf[j].double()/mass[j].clamp_min(1.)) for j in (0,1))
    f = torch.cat([support(a,b,ridge),support(b,a,ridge)],1)/math.sqrt(2.)
    scale = f.square().sum()
    spectra = .5*(a[1].square().sum()+b[1].square().sum())
    x = f if old is None else torch.cat([old.double(),f],1)
    u,s,_ = torch.linalg.svd(x,full_matrices=False)
    kept = (u[:,:k]*s[:k]).float().contiguous()
    tail = s[k:].square()
    peak = float(tail[0]) if len(tail) else 0.
    return kept,[float(spectra),float(scale),peak,float(tail.sum()),float(kept.square().sum())]


class ConsensusMetric(SplitMetric):
    names = ("observed","confirmed","peak","discarded","carried")

    def __init__(self,params,lr=.1,*,trial=31771,oversample=2,ridge=1.,**kwargs):
        if not (isinstance(trial,int) and isinstance(oversample,int) and
                oversample>0 and math.isfinite(ridge) and ridge>0):
            raise ValueError("invalid sketch settings")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            if not cfg["guard"] or not cfg["split"]:
                raise ValueError("need the split and gradient halfspace")
            cfg.update(trial=trial,oversample=oversample,ridge=ridge)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim<2:
            return
        cfg = next(c for c in self.param_groups if any(q is p for q in c["params"]))
        m,n = s["entry"].shape
        k = min(cfg["rank"],max(1,min(m,n)//4))
        # Local RNG does not advance the trainer's draws.
        generator = torch.Generator(device=p.device)
        generator.manual_seed(cfg["trial"]+131071*m+8191*n+65537*s.get("age",0))
        s["k"] = k
        s["probe_a"] = random_pair(p,m,k*cfg["oversample"],generator)
        s["probe_b"] = random_pair(p,n,k*cfg["oversample"],generator)
        s["samples"] = p.new_zeros(2)

    def _kernel(self,active):
        for p,cfg in active:
            if p.ndim<2:
                continue
            s = self.state[p]
            odd = torch.floor(s["audit"][0]/cfg["span"]).remainder(2.)
            g = unit(p.grad.flatten(1))
            update(g,s["probe_a"],odd)
            update(g.T,s["probe_b"],odd)
            s["samples"].add_(torch.stack([1.-odd,odd]))
        super()._kernel(active)

    @torch.no_grad()
    def finish_task(self):
        self.invalidate()
        lines,sizes,steps,records = [],0,[],[]
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s = self.state.get(p,{})
                if "audit" not in s:
                    continue
                line = s["audit"].double().cpu()
                if not torch.isfinite(line).all() or not torch.isfinite(p).all():
                    raise ArithmeticError("nonfinite update")
                steps.append(int(line[0]))
                keep = dict(previous=True,score=s["score"])
                sizes += s["score"].nbytes
                if p.ndim>=2:
                    age = s.get("age",0)+1
                    a,l = consensus(s["probe_a"],s["samples"],s.get("left"),s["k"],cfg["ridge"])
                    b,r = consensus(s["probe_b"],s["samples"],s.get("right"),s["k"],cfg["ridge"])
                    keep.update(left=a,right=b,age=age)
                    sizes += a.nbytes+b.nbytes+8
                    records.append([*map(int,s["entry"].shape),*s["samples"].tolist(),*l,*r])
                    lines.append(line)
                self.state[p] = keep
        if not steps:
            raise ValueError("no updates")
        total = torch.stack(lines).sum(0) if lines else torch.zeros(len(self.columns))
        keys = ["rows","cols","even","odd"]+[f"{s}_{k}" for s in ("left","right") for k in self.names]
        return dict(blocks=len(lines),steps=max(steps),min_steps=min(steps),history_bytes=sizes,
                    totals=dict(zip(self.columns,total.tolist(),strict=True)),
                    consensus=records,consensus_columns=keys)
