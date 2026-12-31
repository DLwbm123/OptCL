"""An Adam optimizer with right-side low-rank response memory and a bounded small inverse."""
import math
import torch
from matrix_probe_v364.optimizer import normalized
from matrix_window_v363.optimizer import merge


def marginal(variance,eps_scaled):
    # A common multiplicative bias correction cancels under mean normalization.
    d=variance.sqrt().mean(1,keepdim=True)+eps_scaled
    return .5+.5*d/d.mean(-1,keepdim=True).clamp_min(1e-30)


def invert(k):
    """Eight-term Neumann polynomial via repeated squaring."""
    i=torch.eye(k.size(-1),device=k.device,dtype=k.dtype)
    square=k@k
    return ((i-k)@(i+square))@(i+square@square)


def solve(w,q,t,h,d,diagnose):
    """Use h as the Euclidean shrinkage. D changes the metric, not the penalty."""
    alpha=h/(1-h)
    root=alpha[:,None].sqrt()
    b=q*root
    u=b/d.mT
    k=b.mT@u
    inv=invert(k)
    z=(w@q-t)*root
    delta=(z@inv)@u.mT
    new=w-delta
    if not diagnose:
        return new,None
    eye=torch.eye(k.size(-1),device=k.device,dtype=k.dtype)
    residual=((eye+k)@inv-eye).abs().amax()
    stored=w-new
    linear=z@b.mT
    err=stored*d+(stored@b)@b.mT-linear
    def sq(a):
        return a.square().sum()
    before=sq(z)
    after=sq(z-stored@b)
    diff=(stored.square()*d).sum()
    sums=torch.stack([sq(err),sq(linear),sq(stored),before,after,diff,
                      (stored!=0).any((1,2)).float().sum(),w.new_tensor(float(len(w)))])
    return new,(sums,residual)


class MarginalAdam(torch.optim.Adam):
    """One uninterrupted parameter group. Current weights and total gradients only."""

    def __init__(self,params,lr=5e-5,*,gain=.05395185521001596,mode="metric",seed=0,diagnostics=False):
        super().__init__(params,lr=lr)
        if len(self.param_groups)!=1 or not (0<=gain<=.055):
            raise ValueError("one group and gain in [0,.055] required")
        if mode not in ("metric","identity","sign","reset"):
            raise ValueError("unknown experiment")
        self.param_groups[0].update(gain=gain,mode=mode,seed=seed,tick=0)
        self.layout=None
        self.diagnostics=diagnostics

    def load_state_dict(self,state_dict):
        super().load_state_dict(state_dict)
        self.layout=None

    def _prepare(self):
        groups={}
        params=self.param_groups[0]["params"]
        for p in params:
            if p.ndim>=2:
                groups.setdefault(p.flatten(1).shape,[]).append(p)
        if not groups:
            raise ValueError("no matrices")
        self.layout=list(groups.values())
        self.totals=params[0].new_zeros(8,dtype=torch.float64)
        self.error=params[0].new_zeros(())

    @torch.no_grad()
    def step(self,closure=None):
        if closure is not None:
            raise ValueError("provide gradients before calling step")
        if self.layout is None:
            self._prepare()
        group=self.param_groups[0]
        mode=group["mode"]
        if not 0<=group["gain"]<=.055 or group["eps"]<=0:
            raise ValueError("invalid calibration")
        if any(p.grad is None or p.grad.layout!=torch.strided or p.dtype!=torch.float32
               for p in group["params"]):
            raise ValueError("fixed parameter set and strided FP32 gradients required")
        # Adam populates its own state before extra entries are added.
        super().step()
        tick=group["tick"]+1
        group["tick"]=tick
        sample=(tick-1)%10==0
        refresh=tick%20==0
        correct=tick>40 and tick%5==0 and group["lr"]>0 and group["gain"]>0
        if not (sample or refresh or correct):
            return
        for j,ps in enumerate(self.layout):
            p=ps[0]
            s=self.state[p]
            m,n=p.flatten(1).shape
            count=len(ps)
            if "basis" not in s:
                s.update(basis=p.new_zeros(count,n,32),energy=p.new_zeros(count,32),
                         target=p.new_zeros(count,m,32))
                if mode=="sign":
                    rng=torch.Generator(device=p.device)
                    rng.manual_seed(209893+group["seed"]+j*193939)
                    s["sign"]=torch.randint(0,2,(count,n,1),generator=rng,device=p.device).float()*2.-1.
            if sample:
                g=torch.stack([v.grad.flatten(1) for v in ps])
                width=min(8,m)
                rng=torch.Generator(device=p.device)
                rng.manual_seed(group["seed"]+j*1000003+tick-1)
                om=torch.randn(count,m,width,generator=rng,device=p.device,dtype=p.dtype)
                e=normalized(g).mT@(om/math.sqrt(width))
                if mode=="sign":
                    e=e*s["sign"]
                s["rows"]=torch.cat([s["rows"],e],2) if "rows"in s else e
            if not (correct or refresh):
                continue
            w=torch.stack([v.flatten(1) for v in ps])
            if correct:
                if mode=="identity":
                    d=w.new_ones(count,1,n)
                else:
                    variance=torch.stack([self.state[v]["exp_avg_sq"].flatten(1)for v in ps])
                    d=marginal(variance,group["eps"]*math.sqrt(1.-group["betas"][1]**tick))
                w,log=solve(w,s["basis"],s["target"],s["shrink"],d,self.diagnostics)
                for v,u in zip(ps,w.unbind(),strict=True):
                    v.copy_(u.reshape_as(v))
                if log is not None:
                    self.totals.add_(log[0])
                    self.error.copy_(torch.maximum(self.error,log[1]))
            if refresh:
                if "pending"in s:
                    e,y=s.pop("pending")
                    target=s["entry"] if mode=="reset" and tick>40 else s["target"]
                    q,t,ev=merge(s["basis"],target,s["energy"].double(),e,y,
                               torch.ones(count,e.size(2),dtype=torch.double,device=p.device))
                    s.update(basis=q.float(),target=t.float(),energy=ev.float())
                    rho=(ev/ev[:,:1].clamp_min(1e-30)).float()
                    s["shrink"]=group["gain"]*(1.-(1.+rho).pow(-5))
                    if mode=="reset":
                        s["entry"]=w@s["basis"]
                incoming=s.pop("rows")
                s["pending"]=(incoming,w@incoming)

    def report(self):
        assert self.diagnostics
        cols=("resid_sq","force_sq","change_sq","before","after","movement","changed","active")
        result=dict(zip(cols,self.totals.tolist(),strict=True))
        result["max_inverse_error"]=self.error.item()
        assert all(map(math.isfinite,result.values()))
        assert result["max_inverse_error"]<1e-5 and result["force_sq"]>0
        return result


def make(params,arm,plan):
    return MarginalAdam(params,lr=plan["lr_adam"],gain=plan["constant"],mode=arm,diagnostics=True)
