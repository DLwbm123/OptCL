"""One feasible quartic step and a bounded history of low-rank joint observations.

Inputs are parameter matrices, total gradients and learning rates. All batches
in this file are batches of equal-sized parameter blocks, never examples.
"""
import math
from pathlib import Path

import torch

root = Path(__file__).resolve().parent.parent


def dot(x, y):
    return (x*y).sum((-1, -2), keepdim=True)


def norm(x):
    return torch.linalg.vector_norm(x, dim=(-1, -2), keepdim=True)


def gram(x):
    return x @ x.mT


def cubic(z):
    """Positive root of x + z x^3 = 1, continuous at z=0."""
    v = torch.sinh(torch.asinh(1.5*torch.sqrt(3*z))/3)
    return 3/(3+4*v.square())


def limits(z, q, radius, chi):
    """Return physical intervals, including when the signed displacement is zero."""
    lo, hi = -radius-z, radius-z
    if chi == 1.:
        return lo, hi
    spare = (chi*radius.square()+q-z.square()).clamp_min(0.)
    edge = spare/(2*torch.where(z==0, 1., z))
    return torch.where(z<0, torch.maximum(lo, edge), lo), torch.where(z>0, torch.minimum(hi, edge), hi)


class Bank:
    """Carry active factors and two scalar path statistics per direction."""
    def __init__(self, x, records, chi):
        b, m, n = x.shape
        k = max(map(len, records))
        assert k > 0 and b == len(records)
        self.chi = chi
        r = next(rec["L"].shape[1] for group in records for rec in group)
        left, right = torch.zeros(b, m, k*r, dtype=x.dtype), torch.zeros(b, n, k*r, dtype=x.dtype)
        state = torch.zeros(3, b, k, 1, dtype=torch.double)
        state[0].fill_(1.)
        inv = torch.eye(k, dtype=torch.double).repeat(b, 1, 1)
        for i, group in enumerate(records):
            for j, rec in enumerate(group):
                left[i,:,j*r:(j+1)*r], right[i,:,j*r:(j+1)*r] = rec["L"], rec["V"]
                state[:,i,j,0] = torch.tensor([rec["B"],rec["z"],rec["q"]],dtype=torch.double)
            if group:
                inv[i,:len(group),:len(group)] = torch.linalg.inv(geometry(group))
        self.L, self.V, self.inv = left.to(x), right.to(x), inv.to(x)
        self.k, self.r, self.records = k, r, records
        self.radius, self.z, self.q = state.to(x.device).unbind()
        self.dtype = x.dtype

    def obs(self, x):
        blocks = ((x @ self.V)*self.L).view(len(x), x.size(1), self.k, self.r)
        return blocks.sum((1,3)).unsqueeze(-1)

    def lift(self, y):
        factors = (self.L.view(len(y), -1, self.k, self.r)*y.unsqueeze(1)).flatten(2)
        return factors @ self.V.mT

    def interval(self):
        return limits(self.z, self.q, self.radius, self.chi)

    def close(self):
        values = torch.stack((self.z,self.q),-1).squeeze(-2).tolist()
        for group, rows in zip(self.records, values, strict=True):
            for rec, (z,q) in zip(group,rows):
                rec.update(z=z, q=q)
                assert q>=0 and abs(z)<=rec["B"] and z*z-q<=self.chi*rec["B"]**2+1.e-24
        return self.records


def geometry(records):
    """Small Gram matrix by contraction, even when the atoms are not orthogonal."""
    l = torch.stack([s["L"] for s in records]).double()
    v = torch.stack([s["V"] for s in records]).double()
    return ((l[:,None].mT @ l)*(v[:,None].mT @ v)).sum((-1,-2))


def select(records, k, tol):
    """Consider the full set, then deleting one. On ties keep older entries."""
    if not records:
        return []
    q = geometry(records)
    if len(records)<=k and torch.linalg.eigvalsh(q)[0]>=tol:
        return records
    best, top = None, -math.inf
    for j in reversed(range(len(records))):
        ids = [i for i in range(len(records)) if i!=j]
        part = q[ids][:,ids]
        d = torch.linalg.eigvalsh(part)
        if len(ids) and d[0]<tol:
            continue
        score = float(d.log().sum())+sum(math.log(records[i]["weight"]) for i in ids)
        if score>top:
            best, top = [records[i] for i in ids], score
    assert best is not None
    return best


def segment(x, d, h, beta, r0, steps):
    """Minimize the quartic on a feasible chord by scalar bisection."""
    w, t = dot(x,d), dot(d,d)
    upper = ((w.square()+t*(1-dot(x,x)).clamp_min(0)).sqrt()-w)/t.clamp_min(1.e-30)
    upper = upper.clamp(0.,1.)
    r1, r2 = x @ d.mT, gram(d)
    r1 = r1+r1.mT
    c0 = dot(h,d)
    c1 = t+beta*(.5*dot(r1,r1)+dot(r0,r2))
    c2 = 1.5*beta*dot(r1,r2)
    c3 = beta*dot(r2,r2)
    lo, hi = torch.zeros_like(upper), upper
    for _ in range(steps):
        mid = .5*(lo+hi)
        negative = ((c3*mid+c2)*mid+c1)*mid+c0<0
        lo, hi = torch.where(negative,mid,lo), torch.where(negative,hi,mid)
    end = ((c3*upper+c2)*upper+c1)*upper+c0
    alpha = torch.where(end<=0, upper, .5*(lo+hi))
    diff = (((.25*c3*alpha+c2/3)*alpha+.5*c1)*alpha+c0)*alpha
    alpha = torch.where((diff<=0)&(c0<0),alpha,0.)
    return x+alpha*d


def solve(g, bank, lo, hi, gamma, a0, steps=14):
    """g has unit Frobenius norm or is zero. Work with the short side first."""
    r = gram(g)
    rank = 1/dot(r,r).clamp_min(1.e-24)
    beta = gamma*rank
    beta = torch.where(rank>g.size(1)+.5,0.,beta)
    if bank is None:
        x, r0 = a0*g, a0**2*r
        clipped = null = torch.zeros_like(rank, dtype=torch.bool)
    else:
        v = bank.obs(g)
        cap = torch.where(v<0, -lo, hi)/v.abs().clamp_min(1.e-24)
        a = cap.amin(1,keepdim=True).clamp(0.,a0)
        clipped = a<a0
        value = .5*a.square()+.25*gamma*a.pow(4)-a
        u = g-bank.lift(bank.inv @ v)
        c = norm(u)
        direction = u/c.clamp_min(1.e-12)
        ru = gram(direction)
        coeff = beta*dot(ru,ru)
        b = c*cubic(coeff*c.square())
        null = (c>1.e-5)&((.5*b.square()+.25*coeff*b.pow(4)-c*b)<value)&clipped
        x = torch.where(null,b*direction,a*g)
        r0 = torch.where(null,b.square()*ru,a.square()*r)
    h = x+beta*(r0 @ x)-g
    if bank is None:
        d = -h
        changed = clipped
    else:
        y, ah = bank.obs(x), bank.obs(h)
        changed = ((y-ah<lo)|(y-ah>hi)).any(1,keepdim=True)
        coord = (y-bank.inv @ ah).clamp(min=lo,max=hi)-y
        adjust = bank.lift(bank.inv @ (ah+coord))
        d = torch.where(changed,adjust-h,-h)
    solution = segment(x,d,h,beta,r0,steps)
    return solution, (clipped,null,changed), rank


def basis(g, width, rng):
    """Thin orthogonalization in FP64. Drop deficient columns, pad for batching."""
    def orth(x):
        cols = []
        for y in x.unbind(1):
            z = y.clone()
            for _ in range(2):
                for v in cols:
                    z -= v.dot(z)*v
            if z.norm()>1.e-10*y.norm():
                cols.append(z/z.norm())
        return torch.stack(cols,1) if cols else x[:,:0]
    x = g.double()
    u = orth(x @ torch.randn(x.shape[1],width,dtype=torch.double,generator=rng))
    v = orth(x.mT @ u)
    # Coordinates with a zero-padded factor have identically zero energy.
    return tuple(torch.nn.functional.pad(t,(0,width-t.shape[1])).to(g) for t in (u,v))


class Sketch:
    def __init__(self, w, width):
        b,m,n = w.shape
        r = self.r = min(m,n,width)
        self.u, self.v = w.new_zeros(b,m,r), w.new_zeros(b,n,r)
        self.C = w.new_zeros(b,r*r,r*r,dtype=torch.double)
        self.R = torch.zeros_like(self.C)
        self.b = w.new_zeros(b,r*r,1,dtype=torch.double)
        self.start = [None]*b
        self.ready = False

    def begin(self,grad,step,rng):
        if self.ready:
            return
        for i,block in enumerate(grad.detach().cpu()):
            if self.start[i] is None and block.norm()>0:
                u,v = basis(block,self.r,rng)
                self.u[i].copy_(u)
                self.v[i].copy_(v)
                self.start[i] = step
        self.ready = all(x is not None for x in self.start)

    def coords(self,x):
        return (self.u.mT @ (x @ self.v)).flatten(1).unsqueeze(2).double()

    def record(self,g,delta):
        c, d = self.coords(g), self.coords(delta)
        self.C.add_(gram(c))
        self.b.add_(d)
        self.R.add_(gram(d))

    def finish(self, calls, rho, stage):
        entries, report = [], []
        for t,u,v,C,b,R in zip(self.start,self.u.cpu(),self.v.cpu(),self.C.cpu(),
                               self.b.cpu(),self.R.cpu(),strict=True):
            if t is None:
                entries.append(None)
                report.append(dict(energy=0.,leading=0.,radius=0.))
                continue
            C = C/(calls-t)
            eig, vec = torch.linalg.eigh(C)
            weight = float(eig[-1])
            tied = vec[:,eig>=weight-1.e-12*abs(weight)]
            proj = tied @ tied.mT
            h = proj[:,proj.diag().argmax()]
            h = h/h.norm()
            B = rho*math.sqrt(max(float(((h @ b).square()+h @ R @ h)/2),0.))
            report.append(dict(energy=float(C.trace()),leading=weight,radius=B))
            item = None
            if weight>0 and B>0:
                L = u @ h.view(self.r,self.r).to(u)
                length = ((L.double().mT @ L.double())*(v.double().mT @ v.double())).sum().sqrt()
                assert abs(float(length)-1)<1.e-5
                item = dict(L=L/float(length),V=v.clone(),weight=weight,B=B/float(length),z=0.,q=0.,born=stage)
            entries.append(item)
        return entries,report


class Block:
    """One group with a common shape. The ablation can replay scalar lengths only."""
    fields = ("rejected","zero_gradient","clipped_ray","null_ray","projected",
              "extra_ray","at_face","adjusted","saturation","gain","length","effective_rank",
              "length_error","violated","negative","max_step","turn")
    peaks = ("length_error","violated","negative","max_step")

    def __init__(self,w,rule,cfg,prior,stage):
        self.transposed = w.shape[1]>w.shape[2]
        x = self.orient(w)
        self.shape = x.shape
        self.rule, self.cfg, self.stage = rule, cfg, stage
        self.gamma, self.a0 = cfg["gamma"], cfg["ray_root"]
        assert abs(self.a0+self.gamma*self.a0**3-1)<1.e-10
        self.scale = cfg["ray_rms"]*math.sqrt(x.shape[1]*x.shape[2])/self.a0
        self.memory = rule in ("path","absolute")
        self.chi = cfg["chi"] if rule=="path" else 1.
        self.sketch = Sketch(x,cfg["width"]) if self.memory else None
        self.bank = Bank(x,prior,self.chi) if prior and any(prior) else None
        assert (self.memory or self.bank is None)
        self.totals = w.new_zeros(len(w),len(self.fields),dtype=torch.double)
        self.maxima = torch.zeros_like(self.totals)

    def orient(self,x):
        return x.mT if self.transposed else x

    def begin(self,grad,step,rng):
        if self.memory:
            self.sketch.begin(self.orient(grad),step,rng)

    def update(self,weights,grad,multiplier,target=None):
        w, raw = self.orient(weights), self.orient(grad)
        gnorm = norm(raw)
        g = -raw/gnorm.clamp_min(1.e-24)
        s = self.scale*multiplier
        bank = self.bank
        lo = hi = None
        if bank is not None:
            lower,upper = bank.interval()
            lo,hi = (bound.to(w.dtype)/s for bound in (lower,upper))
        x, (clipped,null,changed), rank = solve(g,bank,lo,hi,self.gamma,self.a0,self.cfg["bisections"])
        extra = at_face = adjusted = saturation = torch.zeros_like(gnorm)
        if bank is not None:
            # A small FP32 interior guard before conversion to a representable W.
            # Never fix a step after committing it. The exact interval is checked below.
            y = bank.obs(x)
            margin = torch.minimum(.125*(hi-lo),torch.full_like(hi,self.cfg["guard"]))
            inside = y.clamp(min=lo+margin,max=hi-margin)
            adjusted = (y!=inside).any(1,keepdim=True)
            x = x+bank.lift(bank.inv @ (inside-y))
            ray = self.a0*bank.obs(g)
            abs_ok = ((bank.z+ray.double()*s).abs()<=bank.radius).all(1,keepdim=True)
            extra = clipped&abs_ok
            at_face = ((y<=lo+margin)|(y>=hi-margin)).any(1,keepdim=True)
        proposed = s*x
        if target is not None:
            assert self.rule=="matched" and self.stage>0 and bank is None
            proposed = proposed*(target/norm(proposed).clamp_min(1.e-24))
        candidate = w+proposed
        delta = candidate-w
        length, work = norm(delta), dot(g,delta)
        feasible = (length<=s)&(work>=0)&((gnorm>0)|(length==0))
        if bank is not None:
            readout = bank.obs(delta).double()
            future = bank.z+readout
            energy = bank.q+readout.square()
            ok = ((readout>=lower)&(readout<=upper)&(future.abs()<=bank.radius)
                  &(future.square()-energy<=self.chi*bank.radius.square()))
            feasible = feasible&ok.all(1,keepdim=True)
            commit = torch.where(feasible,readout,0.)
            bank.z.add_(commit)
            bank.q.add_(commit.square())
            saturation = (bank.z.abs()/bank.radius).amax(1,keepdim=True)
            violated = torch.maximum(bank.z.abs()/bank.radius-1,
                      (bank.z.square()-bank.q)/bank.radius.square()-self.chi).amax(1,keepdim=True).clamp_min(0.)
        else:
            violated = torch.zeros_like(length)
        actual = torch.where(feasible,delta,0.)
        length, work = torch.where(feasible,length,0.), torch.where(feasible,work,0.)
        if self.memory:
            self.sketch.record(g,actual)
        error = (length-target).abs()/s if target is not None else torch.zeros_like(work)
        turn = torch.where(length>0,1-work/length.clamp_min(1.e-24),0.)
        metrics = (~feasible,gnorm==0,clipped,null,changed,extra,at_face,adjusted,saturation,
                   work/s,length/s,torch.where(gnorm>0,rank,0.),error,violated,(-work).clamp_min(0.),length/s,turn)
        line = torch.cat([t.reshape(len(w),1) for t in metrics],1).double()
        self.totals.add_(line)
        self.maxima.copy_(torch.maximum(self.maxima,line))
        return self.orient(torch.where(feasible,candidate,w)),length.flatten(),gnorm.flatten(),(work*gnorm).flatten()

    def finish(self,calls):
        mean = self.totals/calls
        assert torch.isfinite(mean).all() and torch.isfinite(self.maxima).all()
        audit = []
        for row,peak in zip(mean.tolist(),self.maxima.tolist(),strict=True):
            s = dict(zip(self.fields,row,strict=True))
            s.update({k:peak[self.fields.index(k)] for k in self.peaks})
            assert s["negative"]==0. and s["violated"]==0. and s["max_step"]<=1.000001
            audit.append(s)
        groups = self.bank.close() if self.bank else [[] for _ in audit]
        if self.memory:
            additions,checks = self.sketch.finish(calls,self.cfg["rho"],self.stage)
            for i,(a,entry,test) in enumerate(zip(audit,additions,checks,strict=True)):
                a.update(test)
                if entry is not None:
                    groups[i] = select(groups[i]+[entry],self.cfg["capacity"],self.cfg["min_eigen"])
                a.update(kept=[r["born"] for r in groups[i]])
        return groups,audit
