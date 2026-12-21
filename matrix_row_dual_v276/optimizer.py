"""Row-constrained dual averaging, using a posterior primal-dual certificate."""
from pathlib import Path
import sys
import math
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_competition_v257.optimizer import LocalMetric,insensitive,leader,adjusted,descent


def ball(x):
    return x/x.norm(dim=1,keepdim=True).clamp_min(1.)


def constrained(z,mu,iterations,tolerance):
    """Simultaneous row balls and column sums. Normalize by the input RMS row length."""
    a = z.double()
    m = a.size(0)
    radius = a.norm()/math.sqrt(m)
    v = a/radius.clamp_min(1.e-25)
    offset = v.mean(0,keepdim=True)
    for _ in range(iterations):
        free = ball((v-offset)/mu)
        offset = offset+mu*free.mean(0,keepdim=True)
    free = ball((v-offset)/mu)
    x = free-free.mean(0,keepdim=True)
    x = x/x.norm(dim=1).max().clamp_min(1.)
    # Dual maximization over the product of balls, primal feasible after repair.
    upper = ((v-offset)*free).sum()-.5*mu*free.square().sum()
    lower = (v*x).sum()-.5*mu*x.square().sum()
    error = (((upper-lower)/m).clamp_min(0.)+1.e-12).mul(2./mu).sqrt()
    proposal = (x*radius).to(z)
    active = radius>1.e-25
    valid = active & (error<=tolerance) & torch.isfinite(proposal).all()
    out = torch.where(valid,proposal,z)
    result = out.double()/radius.clamp_min(1.e-25)
    ref = v.norm(dim=1).max()
    peak = result.norm(dim=1).max()
    length = result.norm()/math.sqrt(m)
    rec = torch.stack([active,valid,ref,peak,length,(result-v).norm()/math.sqrt(m),
                       torch.where(valid,error,0.),torch.where(valid,(peak-1.).clamp_min(0.),0.),
                       result.mean(0).norm()])
    return out,rec.to(z)


class RowDual(AdaptiveMetric):
    row_fields = ("count","accepted","raw_peak","chosen_peak","relative_norm","turn",
                  "peak_bound","peak_violation","peak_common")

    def __init__(self,params,lr=.1,*,curvature=.5,iterations_row=26,row_tolerance=.005,**kwargs):
        if not (0.<curvature<=1. and type(iterations_row) is int and 1<=iterations_row<=80
                and 0.<row_tolerance<1.):
            raise ValueError("invalid reference constraints")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(curvature=curvature,iterations_row=iterations_row,row_tolerance=row_tolerance)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if "total" in s:
            s["row"] = p.new_zeros(len(self.row_fields))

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
        z,record = constrained(z,cfg["curvature"],cfg["iterations_row"],cfg["row_tolerance"])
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

    @torch.no_grad()
    def finish_task(self):
        records = [s["row"].tolist() for s in self.state.values() if "row" in s]
        info = super().finish_task()
        info.update(row_stats=records,row_fields=list(self.row_fields))
        return info
