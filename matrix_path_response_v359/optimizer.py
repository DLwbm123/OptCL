"""Right Gram statistics and control of drift relative to a stage's initial weights."""
from collections import defaultdict
import torch
from matrix_domain_allocation_v358.optimizer import AllocationMetric


def compress(rows, k):
    """FD shrink with a trace-matched isotropic remainder. Optional batch axis."""
    m, n = rows.shape[-2:]
    if m <= k:
        return rows.clone(), rows.new_zeros(rows.shape[:-2])
    # Work on the smaller Gram. Keep all directions if the input width is <= k.
    left = m <= n
    h = rows @ rows.mT if left else rows.mT @ rows
    val, vec = torch.linalg.eigh(h.double())
    width = min(k, m, n)
    cut = val[..., -width-1:-width].clamp_min(0) if width < min(m,n) else 0.
    e = val[..., -width:].clamp_min(0.)
    v = vec[..., -width:].mT
    if left:
        w = ((e-cut).clamp_min(0)/e.clamp_min(1.e-30)).sqrt()
        b = (v * w.unsqueeze(-1)).to(rows) @ rows
    else:
        b = (v * (e-cut).clamp_min(0).sqrt().unsqueeze(-1)).to(rows)
    tail = (rows.square().sum((-1,-2))-b.square().sum((-1,-2))).clamp_min(0.)/n
    return b, tail


def modes(b, tail, scale):
    h = b.double()
    e, u = torch.linalg.eigh(h@h.T)
    good = e>e.max().clamp_min(0.)*1.e-7
    v = ((h.T @ u) * (good/e.clamp_min(1.e-40).sqrt())).to(b)
    off = torch.as_tensor(scale*tail, device=b.device, dtype=b.dtype)
    return v, off + (e.clamp_min(0.)*scale).to(b), off


def update(z, mode, a):
    v, r, tail = mode
    d = (1.+a*tail).reciprocal()
    f = (1.+a*r).reciprocal()
    return z*d + ((z@v)*(f-d))@v.T


def project(y, p, g):
    """Euclidean projection to the ball intersected with the descent halfspace."""
    radius = p.norm()
    n = g/g.norm().clamp_min(1.e-30)
    beta = (n*p).sum()
    ball = y * (radius/y.norm().clamp_min(1.e-30)).clamp_max(1.)
    bad = (n*ball).sum()>beta
    orth = y - n*(n*y).sum()
    # Evaluate the residual radius directly to avoid cancellation for nearly parallel p.
    limit = (p-n*beta).norm()
    plane = n*beta + orth*(limit/orth.norm().clamp_min(1.e-30)).clamp_max(1.)
    return torch.where(bad,plane,ball), bad | (y.square().sum()>radius.square())


def payload(x):
    if isinstance(x, torch.Tensor):
        return x.nbytes
    if isinstance(x,dict):
        return sum(map(payload,x.values()))
    if isinstance(x,(list,tuple)):
        return sum(map(payload,x))
    return 0


class Response(AllocationMetric):
    """Fixed trainable set. Aggregate uncloned total gradient rows only on sampling steps."""
    def __init__(self,params,*,arm,history_rank,every,constant,strength,**kw):
        if arm not in ('endpoint','none','fixed','step','path','safe'):
            raise ValueError(arm)
        if history_rank < 1 or every < 1 or min(constant,strength)<0:
            raise ValueError("invalid history settings")
        self.arm = arm
        self.rank_fd, self.every = history_rank, every
        self.constant, self.strength = constant, strength
        self.right = arm not in ('none','endpoint')
        self.clock = 0
        self.realized_target = True
        super().__init__(params,rule='endpoint' if arm=='endpoint' else 'none',atol=1.e-8,**kw)

    @torch.no_grad()
    def sample(self):
        blocks = defaultdict(list)
        for p in self.param_groups[0]['params']:
            if p.ndim<2 or p.grad is None:
                continue
            d = self.state[p]
            grad = p.grad.flatten(1)
            rows = torch.cat((d['batch'],grad)) if 'batch' in d else grad
            blocks[rows.shape].append((p,rows))
        for group in blocks.values():
            b,lost = compress(torch.stack([pair[1] for pair in group]),self.rank_fd)
            for i,(p,_) in enumerate(group):
                d=self.state[p]
                d['batch']=b[i]
                d['noise']=d.get('noise',0.)+lost[i]
                d['sampled']=d.get('sampled',0)+1

    @torch.no_grad()
    def step(self,closure=None,*,graph=False):
        if self.right and self.clock%self.every==0:
            self.sample()
        super().step(closure,graph=graph)
        self.clock += 1

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if 'audit' in s:
            return
        super()._prepare(p)
        if p.ndim>=2 and 'past_fd' in s:
            b,tail,scale=s['past_fd']
            s['geometry']=modes(b,tail,scale)
            s['path_length']=p.new_zeros(())
            s['safety']=p.new_zeros(6)
            if self.arm=='safe':
                s['rounding']=p.new_zeros(7)

    def _local(self,w,g,h,radius,s,cfg):
        raw,p,cost = super()._local(w,g,h,radius,s,cfg)
        if 'geometry' not in s:
            return raw,p,cost
        mode = s['geometry']
        length=p.norm()
        s['path_length'].add_(length)
        shared=length/s['path_length'].clamp_min(1.e-30)
        if self.arm=='step':
            x=update(p,mode,self.strength)
        else:
            a=self.constant if self.arm=='fixed' else self.strength*shared
            d=w-s['entry']
            x=update(p+d,mode,a)-d
        active=length.new_zeros(())
        size=raw.norm().clamp_min(1.e-20)
        unit_work=(size*g.norm()).clamp_min(1.e-25)
        def excess(z,b):
            return torch.stack([(z.norm()-b.norm()).clamp_min(0.)/size,
                                ((z-b)*g).sum().clamp_min(0.)/unit_work])
        ref=p
        if self.arm=='safe':
            ideal,active=project(x,p,g)
            # Retain the original diagnostic on this trajectory, before and after rounding.
            if self.realized_target:
                ref=(w+p)-w
                y,active=project(x,ref,g)
                bad=excess((w+y)-w,ref).amax()>.001
                x=torch.where(bad,p,y)
                audit=s['rounding']
                trial=torch.cat((excess(ideal,p),excess((w+ideal)-w,p),excess((w+x)-w,p)))
                audit[:6].copy_(torch.maximum(audit[:6],trial))
                audit[6].add_(bad.to(p))
            else:
                x=ideal
        realized=(w+x)-w
        err=excess(realized,ref)
        stats=s['safety']
        stats[:2].copy_(torch.maximum(stats[:2],err))
        stats[2:].add_(torch.stack([active.to(p),length,-(p*g).sum(),(p-realized).square().sum()]))
        return raw,x,cost

    @torch.no_grad()
    def finish_task(self):
        params = self.param_groups[0]['params']
        pending,checks=[],[]
        if self.right:
            for p in params:
                if p.ndim<2:
                    continue
                s=self.state[p]
                n=s['sampled']
                assert n == (self.clock+self.every-1)//self.every
                b,noise=s['batch']/(n**.5),s['noise']/n
                if 'past_fd' in s:
                    past,tail,_=s['past_fd']
                    b,change=compress(torch.cat((past,b)),self.rank_fd)
                    noise=noise+change+tail
                    checks.append(s['safety'])
                pending.append((p,b,noise))
        rounding=[self.state[p]["rounding"] for p in params if "rounding" in self.state[p]]
        # Keep the v358 end-of-stage diagnostics. It clears working tensor state.
        result=super().finish_task()
        extra=dict(trial_max_norm=0.,trial_max_work=0.,projection_count=0,
                   path_sum=0.,base_work=0.,delta_sq=0.)
        if checks:
            z=torch.stack(checks).double()
            assert torch.isfinite(z).all()
            extra.update(zip(extra,torch.cat((z[:,:2].amax(0),z[:,2:].sum(0))).tolist()))
        if rounding:
            z=torch.stack(rounding)
            assert torch.isfinite(z).all()
            extra.update(ideal_max=float(z[:,:2].amax()),ideal_post_max=float(z[:,2:4].amax()),
                         final_to_ideal_max=float(z[:,4:6].amax()),fallback=int(z[:,6].sum()))
        result['extra']=extra
        result['fd']=[]
        if pending:
            mass=torch.stack([b.square().sum()+tail*b.size(1) for p,b,tail in pending])
            trace=float(mass.double().sum())
            assert torch.isfinite(mass).all() and trace>=0.
            coeff=sum(p.numel() for p,_,_ in pending)/trace if trace>0 else 0.
            for (p,b,tail),energy in zip(pending,mass.tolist()):
                scale=coeff/p.size(0)
                self.state[p]['past_fd']=(b,tail,scale)
                result['fd'].append(dict(rows=p.size(0),cols=b.size(1),sketch_rows=b.size(0),
                    samples=(self.clock+self.every-1)//self.every,mass=energy,
                    mean_eig=energy*scale/b.size(1),tail_eig=float(tail)*scale,
                    tail_share=float(tail)*b.size(1)/max(energy,1.e-30)))
            result['history_bytes']=sum(payload(self.state[p]) for p in params)
        self.clock=0
        return result
