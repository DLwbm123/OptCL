"""Directional release in a paired history metric. No data or layer access."""
from pathlib import Path
import sys
import math
import torch

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_anchor_v240.optimizer import LocalMetric
from matrix_split_v230.optimizer import solve,soften,descent


def paired(d,r,rank,previous=(None,None),split=True):
    """Estimate reliable signed modes and merge by a small two-sided SVD."""
    k = min(rank,max(1,min(d.shape)//4))
    x = d.double()
    z = r.double() if split else torch.zeros_like(x)
    rev = x.size(0)>x.size(1)
    y,e = (x.T,z.T) if rev else (x,z)
    a,u = torch.linalg.eigh(y@y.T)
    a,u = a[-k:].clamp_min(0.),u[:,-k:]
    v = (y.T@u)/a.sqrt().clamp_min(1.e-30)
    den = (y.square().sum()+e.square().sum()).clamp_min(1.e-30)
    noise = torch.maximum((e.T@u).square().sum(0),(e@v).square().sum(0))
    score = (a-noise).clamp_min(0.)/den*(a>a.max()*1.e-12)
    if rev:
        u,v = v,u
    u,v = u*score.sqrt(),v*score.sqrt()
    info = torch.stack([score.sum(),score.sum(),a.sum()/den,
                        (y.square().sum()-e.square().sum())/den])
    left,right = previous
    if left is None:
        return u.float().contiguous(),v.float().contiguous(),info,0.,0.
    a = torch.cat([left.double(),u],1)
    b = torch.cat([right.double(),v],1)
    mass = torch.linalg.vector_norm(a,dim=0)
    # The uncompressed signed estimate is A diag(1/mass) B^T.
    q,t = torch.linalg.qr(a,mode="reduced")
    w,h = torch.linalg.qr(b,mode="reduced")
    l,s,rt = torch.linalg.svd((t/mass.clamp_min(1.e-30))@h.T,full_matrices=False)
    s = s*(torch.linalg.vector_norm(a)/torch.linalg.vector_norm(s).clamp_min(1.e-30)).clamp_max(1.)
    tail = s[k:].square()
    aa = (q@l[:,:k])*s[:k]
    bb = (w@rt[:k].T)*s[:k]
    return aa.float().contiguous(),bb.float().contiguous(),info,float(tail.max()) if len(tail) else 0.,float(tail.sum())


def root(a,b,p,g,c):
    """Solve a - bx + sum c_i g_i [p_i-x g_i]_+ = 0 on the positive half-line."""
    def f(x):
        return a-b*x+((c*g)*(p-x[...,None]*g).clamp_min(0.)).sum(-1)
    violation = f(torch.zeros_like(a)).clamp_min(0.)
    upper = violation/b.clamp_min(1.e-30)
    switch = p/torch.where(g!=0.,g,torch.ones_like(g))
    grid = switch.clamp_min(0.).minimum(upper)
    gap = f(grid)
    lo = torch.where(gap>0.,grid,0.).max()
    hi = torch.where(gap<=0.,grid,upper).min()
    left = f(lo).clamp_min(0.)
    right = (-f(hi)).clamp_min(0.)
    dual = lo+(hi-lo)*(left/(left+right).clamp_min(1.e-30))
    return dual,violation


def one_sided(x,g,coeffs,release):
    """Invert the metric, releasing only matching, positively signed diagonals."""
    u,v,l,r,joint = coeffs
    p = ((u.T@x)*v.T).sum(1)
    h = ((u.T@g)*v.T).sum(1)
    # l,r are negative corrections, and joint restores the intersection.
    shrink = (-(l[:,0]+r[0]+joint.diagonal())).clamp(0.,1.)
    c = release*shrink
    y = solve(x,coeffs)
    n = solve(g,coeffs)
    a = (g*y).sum()
    b = (g*n).sum().clamp_min(0.)
    dual,cost = root(a,b,p,h,c)
    extra = c*(p-dual*h).clamp_min(0.)
    d = y-dual*n+(u*extra)@v.T
    return d,cost,extra.square().sum(),dual


class PairedMetric(LocalMetric):
    def __init__(self,params,lr=.1,*,release=1.,**kwargs):
        if release not in (0.,1.):
            raise ValueError("choose symmetric or one-sided")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            if not cfg["guard"]:
                raise ValueError("descent constraint required")
            cfg["release"] = release

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim>=2:
            s["signed"] = p.new_zeros(4)

    def _local(self,w,g,h,radius,s,cfg):
        if s["coeffs"] is None or not cfg["release"]:
            return super()._local(w,g,h,radius,s,cfg)
        proposal = -radius*s["scale"]*soften(h,cfg["iterations"])
        d,cost,extra,dual = one_sided(proposal,g,s["coeffs"],cfg["release"])
        work = (g*d).sum()
        denom = (g.square().sum()*d.square().sum()).sqrt().clamp_min(1.e-30)
        relative = work/denom
        s["signed"][:2].add_(torch.stack([extra,(dual>0).to(d)]))
        errors = torch.stack([relative.clamp_min(0.),relative.abs()*(dual>0)])
        s["signed"][2:].copy_(torch.maximum(s["signed"][2:],errors))
        return proposal,d,cost

    @torch.no_grad()
    def finish_task(self):
        self.invalidate()
        stats,sizes,steps,vectors,measure = [],0,[],[],[]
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
                    d = p.flatten(1)-s["entry"]
                    contrast = s["contrast"]-(s["balance"]/line[0].item())*d
                    left,right,q,peak,tail = paired(d,contrast,cfg["rank"],
                                                    (s.get("left"),s.get("right")),cfg["split"])
                    keep.update(left=left,right=right)
                    sizes += left.nbytes+right.nbytes
                    stats.append(line)
                    vectors.append([*map(int,d.shape),float(s["score"]),float(s["scale"]),
                                    *q.tolist(),float(left.square().sum()),float(right.square().sum())])
                    measure.append([*s["signed"].tolist(),peak,tail])
                self.state[p] = keep
        if not steps:
            raise ValueError("no updates")
        total = torch.stack(stats).sum(0) if stats else torch.zeros(len(self.columns))
        return dict(blocks=len(stats),steps=max(steps),min_steps=min(steps),history_bytes=sizes,
                    totals=dict(zip(self.columns,total.tolist(),strict=True)),prior_stats=vectors,
                    prior_columns=["rows","cols","score","scale","left","right","raw",
                                   "agreement","carried_left","carried_right"],
                    signed=measure,signed_columns=["released_sq","active","violation","binding_error",
                                                  "omitted_peak","omitted_mass"])
