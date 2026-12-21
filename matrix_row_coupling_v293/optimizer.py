"""Row balls, centering and a quartic cost for correlated row directions."""
from pathlib import Path
import math
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_row_dual_v276.optimizer import (
    RowDual,LocalMetric,insensitive,leader,adjusted,descent,ball
)


def gram(x):
    return x@x.T if x.size(0)<=x.size(1) else x.T@x


def cube(x):
    return x@(x.T@x) if x.size(0)>x.size(1) else (x@x.T)@x


def concentration(x):
    g=gram(x)
    return g.square().sum()/g.trace().square().clamp_min(1.e-24)


def parameters(rows,cols,mix):
    return .5*(1.-mix),.5*mix*(min(rows-1,cols)/rows)


def coupled(z,mix,steps,tol):
    """Projected splitting followed by a feasible repair and a dual gap."""
    m=z.size(0)
    radius=z.double().norm()/math.sqrt(m)
    scale=radius.clamp_min(1.e-25)
    v=z.double()/scale
    a,b=parameters(m,z.size(1),mix)
    # The iterates may be approximate. Only the final primal gap controls admission.
    x=ball(2.*v)
    eta=1.8/(a+3.*b*m)
    u=x+eta*(v-.5*x)
    offset=torch.zeros_like(v[:1])
    for _ in range(steps):
        x=ball(u)
        trial=2.*x-u+eta*(v-a*x-b*cube(x))
        shift=trial.mean(0,keepdim=True)
        u=u+(trial-shift)-x
        offset=shift/eta
    x=ball(u)
    x=x-x.mean(0,keepdim=True)
    x=x/x.norm(dim=1).max().clamp_min(1.)
    dual=v-a*x-b*cube(x)-offset
    y=ball(x+dual/a)
    gap=((dual*(y-x)).sum()-.5*a*(y-x).square().sum()).clamp_min(0.)
    value=x*scale
    cand=value.to(z)
    bound=((2./a)*(gap/m+1.e-12)).sqrt()+(cand.double()-value).norm()/(scale*math.sqrt(m))
    active=radius>1.e-25
    accept=active & torch.isfinite(cand).all() & (bound<=tol)
    out=torch.where(accept,cand,z)
    chosen=out.double()/scale
    def measured(x):
        return torch.where(accept,x,0.)
    q=chosen.norm()/math.sqrt(m)
    rec=torch.stack([active,accept,q,(chosen-v).norm()/math.sqrt(m),
                     concentration(v),concentration(chosen),measured(bound),measured(gap/m),
                     measured(chosen.mean(0).norm()),measured((chosen.norm(dim=1).max()-1.).clamp_min(0.)),
                     measured((q-1.).clamp_min(0.))])
    return out,rec.to(z)


class CoupledRows(RowDual):
    row_fields=("count","accepted","relative_norm","turn","initial_spectrum","final_spectrum",
                "peak_bound","peak_gap","peak_mean","peak_row","peak_fro")

    def __init__(self,params,lr=.1,*,mix=.5,n_inner=48,coupling_tol=.005,**kwargs):
        if not (0.<=mix<1. and type(n_inner) is int and 0<=n_inner<=192 and
                0.<coupling_tol<1.):
            raise ValueError("invalid row coupling")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(mix=mix,n_inner=n_inner,coupling_tol=coupling_tol)

    def _local(self,w,g,h,radius,s,cfg):
        proposal,y,cost = LocalMetric._local(self,w,g,h,radius,s,cfg)
        if "total" not in s or cfg["weight"]==0.:
            return proposal,y,cost
        gamma = 1.-cfg["window"]
        s["combined"].lerp_(g.sum(0).square().sum(),gamma)
        s["mass"].lerp_(g.square().sum(),gamma)
        q = insensitive(s["combined"],s["mass"],cfg["threshold"])
        gate = cfg["weight"]*q*(2.*s["scale"]-1.).square()
        d = g-g.mean(0,keepdim=True)
        s["total"].add_(d)
        s["energy"].add_(d.square().sum())
        limit = cfg["size"]*math.sqrt(g.size(0))
        orig,n,b = leader(s["total"],s["energy"],limit,cfg["noise"])
        z,gain = orig,n.new_ones(())
        pressure = cfg["coefficient"]*s["exposure"]
        if pressure>0.:
            z,n,b,gain = adjusted(s["total"],s["energy"],limit,cfg["noise"],pressure)
        z,record = coupled(z,cfg["mix"],cfg["n_inner"],cfg["coupling_tol"])
        info = s["row"]
        info[:6].add_(record[:6])
        info[6:].copy_(torch.maximum(info[6:],record[6:]))
        rate = min(1.,cfg["tracking"]*cfg["lr"]/cfg["base"])
        update = torch.lerp(y,rate*(z-w),gate)
        actual,dual = descent(update,g,None)
        s["dual"].add_(torch.stack([gate,(n>=b).to(g),(dual>0.).to(g),
                                    (actual-y).square().sum(),-(actual*g).sum()]))
        vals = s["response"]
        vals[:4].add_(torch.stack([gain,orig.norm(),z.norm(),(z-orig).norm()]))
        up = (g*actual).sum().clamp_min(0.)/(g.norm()*actual.norm()).clamp_min(1.e-30)
        vals[4:].copy_(torch.maximum(vals[4:],torch.stack([z.norm()/limit,up])))
        return proposal,actual,cost
