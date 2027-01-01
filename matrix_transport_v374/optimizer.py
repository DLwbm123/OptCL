"""An uninterrupted Adam optimizer with transport of change evidence in a moving basis."""
import math
import torch
from matrix_probe_v364.optimizer import normalized


def signature(grad,avg,log_size):
    """Previous Adam moment. Gradient first moments are zero before step one."""
    def norms(xs):
        return torch.stack(torch._foreach_norm(xs,2))
    ng=norms(grad)
    x=ng.clamp_min(1.e-15).log()-log_size
    if avg is None:
        y=torch.zeros_like(ng)
    else:
        nm=norms(avg)
        nsum=norms(torch._foreach_add(grad,avg))
        den=2.*nm*ng
        y=(nsum.square()-ng.square()-nm.square())/den.clamp_min(1.e-30)
        y=torch.where(den>1.e-30,y.clamp(-1.,1.),0.)
    return torch.stack([x-x.mean(),y])


def update(s,tick,x):
    """Score a block before adding it to the moving background, as in v368."""
    if tick==1:
        s["acc"]=torch.zeros_like(x)
        s["sq"]=x.new_zeros((2,))
    s["acc"].add_(x)
    s["sq"].add_(x.square().sum(-1))
    if tick%5:
        return None
    m,v=s["acc"]*.2,s["sq"]*.2
    s["acc"].zero_()
    s["sq"].zero_()
    if tick==5:
        s["mean"],s["second"],s["nu"]=m,v,.2
        return None
    nu=s["nu"]
    var=(s["second"]-s["mean"].square().sum(-1)).clamp_min(0.)/(1.-nu)
    score=(m-s["mean"]).square().sum(-1)/((.2+nu)*var).clamp_min(1.e-12)
    s["mean"].lerp_(m,.25)
    s["second"].lerp_(v,.25)
    s["nu"]=.75**2*nu+.25**2*.2
    if tick<=40:
        return None
    return score.min()


def combine(q,t,e,c,v,wv):
    """Rotate memory and a whitened submeasure jointly, discarding weak modes."""
    k=e.size(-1)
    old=e.double().clamp_min(0.).sqrt()[:,None]
    u=torch.cat([q.double()*old,v.double()],dim=2)
    y=torch.cat([t.double()*old,wv.double()],dim=2)
    lam,h=torch.linalg.eigh(u.mT@u)
    lam=lam[:,-k:].flip(-1).clamp_min(0.)
    valid=lam>lam[:,:1]*1e-6
    lam=lam*valid
    h=h[:,:,-k:].flip(-1)*valid[:,None]
    r=h/lam.clamp_min(1e-60).sqrt()[:,None]
    ho=h[:,:k]*(e>0)[:,:,None]
    c1=ho.mT@c.double()@ho
    return (u@r).float(),(y@r).float(),lam.float(),((c1+c1.mT)*.5).float()


def contraction(c,h,mode):
    if mode=="direct":
        return torch.diag_embed(h)
    if mode=="uniform":
        total=(c.diagonal(dim1=-2,dim2=-1)*h).sum(-1,keepdim=True)
        return torch.diag_embed(h*(total/h.sum(-1,keepdim=True).clamp_min(1e-30)))
    r=h.sqrt()
    return c*r[:,:,None]*r[:,None,:]


class TransportAdam(torch.optim.Adam):
    """All signals are computed from total gradients, optimizer state and parameters."""
    def __init__(self,params,lr=5.e-5,*,gain=.05395185521001596,mode="transport",seed=0,diagnostics=False):
        super().__init__(params,lr=lr)
        if len(self.param_groups)!=1 or mode not in ("transport","uniform","direct","sign","reset"):
            raise ValueError("unknown rule or parameter groups")
        if not 0<=gain<=.055:
            raise ValueError("gain outside calibration")
        self.param_groups[0].update(gain=gain,mode=mode,seed=seed,tick=0)
        self.layout=None
        self.diagnostics=diagnostics

    def load_state_dict(self,state_dict):
        super().load_state_dict(state_dict)
        self.layout=None

    def _prepare(self):
        groups={}
        ps=self.param_groups[0]["params"]
        self.matrices=[p for p in ps if p.ndim>=2]
        if not self.matrices:
            raise ValueError("no matrix parameters")
        for p in self.matrices:
            groups.setdefault(p.flatten(1).shape,[]).append(p)
        self.layout=list(groups.values())
        self.log_size=ps[0].new_tensor([.5*math.log(p.numel()) for p in self.matrices])
        self.eye=torch.eye(32,device=ps[0].device,dtype=ps[0].dtype)
        self.traces=[]

    @torch.no_grad()
    def step(self,closure=None):
        if closure is not None:
            raise ValueError("provide gradients before step")
        if self.layout is None:
            self._prepare()
        group=self.param_groups[0]
        mode=group["mode"]
        if any(p.grad is None or p.grad.layout!=torch.strided or p.dtype!=torch.float32 for p in group["params"]):
            raise ValueError("requires dense FP32 parameters and gradients")
        tick=group["tick"]+1
        m=[self.state[p]["exp_avg"] for p in self.matrices] if tick>1 else None
        x=signature([p.grad for p in self.matrices],m,self.log_size)
        super().step()
        group["tick"]=tick
        d=update(self.state[self.matrices[0]],tick,x)
        sample=(tick-1)%10==0
        refresh=tick%20==0
        observe=d is not None
        if not (sample or refresh or observe):
            return
        if observe:
            gamma=(1.-4./d.clamp_min(1.e-12)).clamp_min(0.)
            log=[]
        for j,ps in enumerate(self.layout):
            p=ps[0]
            s=self.state[p]
            rows,cols=p.flatten(1).shape
            n=len(ps)
            if "basis" not in s:
                s.update(basis=p.new_zeros(n,cols,32),energy=p.new_zeros(n,32),
                         target=p.new_zeros(n,rows,32),confidence=p.new_zeros(n,32,32))
                if mode=="sign":
                    rng=torch.Generator(device=p.device)
                    rng.manual_seed(209893+group["seed"]+j*193939)
                    s["sign"]=torch.randint(0,2,(n,cols,1),generator=rng,device=p.device).float()*2.-1.
            if sample:
                g=torch.stack([v.grad.flatten(1) for v in ps])
                width=min(8,rows)
                rng=torch.Generator(device=p.device)
                rng.manual_seed(group["seed"]+j*1000003+tick-1)
                om=torch.randn(n,rows,width,generator=rng,device=p.device,dtype=p.dtype)
                v=normalized(g).mT@(om/math.sqrt(width))
                if mode=="sign":
                    v=v*s["sign"]
                s["rows"]=torch.cat([s["rows"],v],2) if "rows"in s else v
            if not (observe or refresh):
                continue
            w=torch.stack([v.flatten(1) for v in ps])
            if observe:
                c=s["confidence"]
                c.lerp_(self.eye*(s["energy"]>0)[:,None,:],gamma)
                h=s["shrink"]
                shrink=contraction(c,h,mode)
                q=s["basis"]
                change=((w@q-s["target"])@shrink)@q.mT
                if group["lr"]>0:
                    w=w-change
                    for v,u in zip(ps,w.unbind(),strict=True):
                        v.copy_(u.reshape_as(v))
                if self.diagnostics:
                    log.append(torch.stack([shrink.diagonal(dim1=-2,dim2=-1).sum(),
                                            h.sum(),change.square().sum()]))
            if refresh:
                if "pending" in s:
                    v,wv=s.pop("pending")
                    old_t=s["entry"] if mode=="reset"and tick>40 else s["target"]
                    q,t,e,c=combine(s["basis"],old_t,s["energy"],s["confidence"],v,wv)
                    s.update(basis=q,target=t,energy=e,confidence=c)
                    rho=e/e[:,:1].clamp_min(1e-30)
                    s["shrink"]=group["gain"]*(1.-(1.+rho).pow(-5))
                    if mode=="reset":
                        s["entry"]=w@q
                incoming=s.pop("rows")
                s["pending"]=(incoming,w@incoming)
        if observe and self.diagnostics:
            total=torch.stack(log).sum(0)
            self.traces.append(torch.stack([d,gamma,total[0]/total[1].clamp_min(1e-30),total[2]]))

    def report(self):
        a=torch.stack(self.traces)
        assert torch.isfinite(a).all() and (a>=-1.e-6).all()
        assert a[:,2].max()<1.0001
        return dict(blocks=len(a),max_signal=a[:,0].max().item(),events=int((a[:,1]>0).sum()),
                    strength=a[:,2].mean().item(),change_sq=a[:,3].sum().item(),trace=a.tolist())


def make(params,arm,plan):
    return TransportAdam(params,lr=plan["lr_adam"],gain=plan["constant"],mode=arm,diagnostics=True)
