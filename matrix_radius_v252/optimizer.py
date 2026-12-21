"""A stage-wide ellipsoid and a local descent halfspace, without extra gradients."""
from pathlib import Path
import sys
import math
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_anchor_v240.optimizer import LocalMetric,soften
from matrix_split_v230.optimizer import solve


def magnitude(x,a,b,weight):
    return (x.square().sum()+weight*((a.T@x).square().sum()+(x@b).square().sum()))


def shrink(r2,x2):
    return (r2.clamp_min(0.)/x2.clamp_min(1.e-30)).clamp(0.,1.).sqrt()


def project(u,p,g,coeff,u2,previous,variance):
    """Return the minimizer, radius squared, shrinkage and halfspace dual times shrinkage."""
    y,v = solve(p,coeff),solve(g,coeff)
    q = (g*v).sum().clamp_min(1.e-30)
    d,t = (u*g).sum(),(y*g).sum()
    direct = t.clamp_min(0.)/q
    py = (p*y).sum()
    available = (py-t*direct).clamp_min(0.)
    r2 = torch.maximum(u2,previous)+variance*available
    total = (u2+2.*(u*p).sum()+py).clamp_min(0.)
    scale_ball = shrink(r2,total)
    on_plane = scale_ball*(t+d)>d
    scale_plane = shrink(r2-d.square()/q,total-(t+d).square()/q)
    alpha = torch.where(on_plane,scale_plane,scale_ball)
    beta = torch.where(on_plane,(alpha*(d+t)-d).clamp_min(0.)/q,0.)
    x = alpha*y-(1.-alpha)*u-beta*v
    return x,r2,alpha,beta,available,on_plane


class RadiusMetric(LocalMetric):
    columns_stage = ["active","plane","both","scale","size_ref","final_radius_sq",
                     "final_distance_sq","peak_violation","peak_uphill","peak_repair","max_dual"]

    def __init__(self,params,lr=.1,*,variance=2.,**kwargs):
        if not math.isfinite(variance) or variance<1.:
            raise ValueError("require a nonshrinking first budget")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(variance=variance)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim>=2:
            s.update(ellipsoid=p.new_zeros(len(self.columns_stage)))
            if s["coeffs"] is not None:
                s["a"] = s["left"].to(p)
                s["b"] = s["right"].to(p)

    def _local(self,w,g,h,radius,s,cfg):
        if s["coeffs"] is None:
            return super()._local(w,g,h,radius,s,cfg)
        rec = s["ellipsoid"]
        r = s["scale"]*radius
        proposal = -r*soften(h,cfg["iterations"])
        dist = lambda x:magnitude(x,s["a"],s["b"],cfg["penalty"])
        u = w-s["entry"]
        u2 = dist(u)
        step,limit,alpha,beta,ref,plane = project(u,proposal,g,s["coeffs"],u2,rec[5],cfg["variance"])
        written = w+step
        final = dist(written-s["entry"])
        length = limit.sqrt().clamp_min(1.e-20)
        size_gap = (final.sqrt()-length).clamp_min(0.)/length
        uphill = ((written-w)*g).sum().clamp_min(0.)/(r*g.norm()).clamp_min(1.e-30)
        repair = (u2-rec[5]).clamp_min(0.)/limit.clamp_min(1.e-30)
        active = alpha<1.-1.e-6
        rec[:5].add_(torch.stack([active.to(g),plane.to(g),(active&plane).to(g),alpha,ref]))
        rec[5:7].copy_(torch.stack([limit,final]))
        peaks = torch.stack([size_gap,uphill,repair,beta/alpha.clamp_min(1.e-20)])
        rec[7:].copy_(torch.maximum(rec[7:],peaks))
        return proposal,step,beta

    @torch.no_grad()
    def finish_task(self):
        records = [s["ellipsoid"] for s in self.state.values() if "ellipsoid" in s]
        data = super().finish_task()
        if records:
            values = torch.stack(records)
            if not torch.isfinite(values).all():
                raise ArithmeticError("invalid stage constraint")
            data.update(stage_norm=values.tolist(),stage_columns=list(self.columns_stage))
        return data
