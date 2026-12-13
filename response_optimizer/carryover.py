"""First-moment contributions following a parameter correction, with fixed second moments."""
import math
import torch


def factors(t, j, lr, betas, eps):
    """Positive coefficient and denominator floor at the j-th *following* step."""
    b1,b2 = betas
    assert t>0 and j>0 and 0<b1<1 and 0<b2<1 and eps>0 and lr>0
    norm = math.sqrt((1.-b2**(t+j))/b2**j)
    return lr*b1**j*norm/(1.-b1**(t+j)), eps*norm


def total(x):
    return x.sum(dtype=torch.float64)


@torch.no_grad()
def project(u, r, fraction):
    """Nearest scaled first moment with a cap on positive coordinate work.

    Work is measured in the actual proposal minus the weight written back.
    Invalid inputs must not silently take a no-op path. Returned scalars stay on
    the same device so that multiple blocks can be audited in a single sync.
    """
    if not 0.<=fraction<=1. or u.shape!=r.shape or u.device!=r.device or u.dtype!=r.dtype:
        raise ValueError("incompatible vectors or retention")
    if u.dtype not in (torch.float32,torch.float64):
        raise TypeError("projection requires FP32 or FP64")
    x = r*u
    upper = total(x.clamp_min(0.))
    target = upper*fraction
    h = r.square()
    if fraction==0.:
        z = torch.where(x>0,0.,u)
        # Any sufficiently large multiplier works on this face.
        mult = (torch.where(x>0,x,0.)/torch.where(h>0,h,1.)).amax().double()
    elif fraction==1.:
        z = u.clone()
        mult = upper.new_zeros(())
    else:
        # Newton from zero on a decreasing convex piecewise affine function.
        # Each strict increase removes a face or solves the last segment.
        mult = upper.new_zeros(())
        cutoff=2.e-8 if u.dtype==torch.float32 else 2.e-14
        for i in range(48):
            y = x-mult*h
            gap = total(y.clamp_min(0.))-target
            if i in (5,11,23,35) and gap.abs()<=upper*cutoff:
                break
            slope = total(torch.where(y>0.,h,0.))
            mult = mult+torch.where(slope>0.,gap.clamp_min(0.)/slope.clamp_min(1.e-300),0.)
        z = torch.where(x>0.,u.sign()*(u.abs()-mult*r.abs()).clamp_min(0.),u)
    used = total((r*z).clamp_min(0.))
    return z,dict(upper=upper,used=used,target=target,multiplier=mult,
                  error=(used-target).abs()/upper.clamp_min(1.e-300),
                  cost=total((z-u).square()),
                  positive_cost=(1.-fraction)**2*total(torch.where(x>0.,u.square(),0.)),
                  full_cost=(1.-fraction)**2*total(u.square()))


def join(parts):
    return torch.cat([p.view(-1) for p in parts])


def scalars(rows):
    fields = tuple(rows[0])
    values = torch.stack([torch.stack([row[k] for k in fields]) for row in rows]).tolist()
    out = [dict(zip(fields,row)) for row in values]
    if not all(math.isfinite(v) for row in out for v in row.values()):
        raise ArithmeticError("non-finite diagnostic")
    return out


class Observe:
    """Read the unchanged optimizer and follow one consecutive window, no weight writes."""
    @torch.no_grad()
    def __init__(self, groups, opt, proposal, fractions):
        assert len(opt.param_groups)==1 and len(groups)==len(fractions)
        config = opt.param_groups[0]
        assert config["weight_decay"]==0 and not config["amsgrad"] and not config.get("maximize",False)
        self.args = config["lr"],config["betas"],config["eps"]
        self.params = [p for group in groups for p in group]
        self.sizes = [sum(p.numel() for p in group) for group in groups]
        self.t = int(opt.state[self.params[0]]["step"])
        self.j = 0
        self.fractions = [float(v) for v in fractions]
        self.start = join(self.params)
        self.r = proposal-self.start
        self.m = join([opt.state[p]["exp_avg"] for p in self.params])
        self.v = [opt.state[p]["exp_avg_sq"] for p in self.params]
        self.scale = join(self.v).sqrt_().add_(factors(self.t,1,*self.args)[1])
        self.accum = torch.zeros_like(self.start)
        self.max_scale = 0.

    @torch.no_grad()
    def step(self, opt, args, kwargs):
        self.j+=1
        lr,(b1,b2),eps = self.args
        root = math.sqrt(1.-b2**(self.t+self.j))
        a = lr*b1**self.j*root/(1.-b1**(self.t+self.j))
        self.accum.add_(join(self.v).sqrt_().add_(eps*root).reciprocal_(),alpha=a)
        self.max_scale+=factors(self.t,self.j,*self.args)[0]

    @torch.no_grad()
    def finish(self,opt):
        assert self.j>0 and all(opt.state[p]["exp_avg_sq"] is v for p,v in zip(self.params,self.v))
        assert int(opt.state[self.params[0]]["step"])==self.t+self.j
        vectors = [self.r,-self.m/self.scale,self.scale*self.accum,join(self.params)-self.start]
        rows=[]
        for (r,u,h,actual),a in zip(zip(*(v.split(self.sizes) for v in vectors)),self.fractions):
            z,log = project(u,r,a)
            x = r*u
            log.update(rejected=total(r.square()), proposal=total(r*actual), old=total(x*h),
                       positive=total(x.clamp_min(0.)*h), cap=log["upper"]*self.max_scale,
                       projected=total((r*z)*h), projected_positive=total((r*z).clamp_min(0.)*h),
                       projected_cap=log["used"]*self.max_scale,
                       select_old=total(torch.where(x>0.,a*x,x)*h),
                       max_ratio=h.amax().double()/self.max_scale)
            rows.append(log)
        result=scalars(rows)
        for row,a in zip(result,self.fractions):
            row.update(fraction=a,start_step=self.t,horizon=self.j)
        return result
