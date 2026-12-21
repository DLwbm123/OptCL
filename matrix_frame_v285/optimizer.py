"""Bound every centered response by a smooth operator-norm constraint."""
from pathlib import Path
import math
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_competition_v257.optimizer import LocalMetric,insensitive,leader,adjusted,descent


def inverse_root(a,eye,delta,steps):
    """A PSD candidate for the inverse square root, certified by a residual."""
    scale = a.norm()
    b = eye
    defect = a/scale
    for _ in range(steps):
        t = 1.25*eye-.25*defect
        b = b@t
        tt = t@t
        d = tt@defect@tt
        defect = .5*(d+d.T)
    y = (b@b.T)/scale.sqrt()
    residual = ((y@y)@a-eye).norm()
    return y,residual,residual*scale.sqrt()/(delta*delta)


def frame(z,eye,delta,steps,tol):
    m,n = z.shape
    ref = z.double()
    rms = ref.norm()/math.sqrt(m)
    scale = rms.clamp_min(1.e-25)
    v = (ref-ref.mean(0,keepdim=True))/scale
    a = v if m<=n else v.T
    gram = a@a.T
    tau = math.sqrt(m/(m-1.))
    h,res,err = inverse_root(gram+delta*delta*eye,eye,delta,steps)
    y = tau*(h@a)
    value = scale*(y if m<=n else y.T)
    cand = value.to(z)
    bound = (tau*err*v.norm()+(value-cand.double()).norm()/scale)/math.sqrt(m)
    active = rms>1.e-25
    use = active & (bound<=tol) & torch.isfinite(cand).all()
    out = torch.where(use,cand,z)
    relative = out.double()/scale
    u = relative if m<=n else relative.T
    def concentration(g):
        return g.square().sum()/g.trace().square().clamp_min(1.e-24)
    def observed(d):
        return torch.where(use,d,0.)
    ratio = relative.norm()/math.sqrt(m)
    rec = torch.stack([active,use,ratio,(relative-v).norm()/math.sqrt(m),
                       concentration(gram),concentration(u@u.T),
                       observed(res),observed(bound),observed(relative.mean(0).norm()),
                       observed((relative.norm(dim=1).max()-1.).clamp_min(0.)),
                       observed((ratio-1.).clamp_min(0.))])
    return out,rec.to(z)


class FrameMetric(AdaptiveMetric):
    frame_fields = ("count","accepted","relative_norm","turn","raw_concentration",
                    "chosen_concentration","peak_residual","peak_bound","peak_common",
                    "peak_row","peak_radius")

    def __init__(self,params,lr=.1,*,smooth=.125,inner=18,frame_tol=.001,**kwargs):
        if not (0.<=smooth<math.inf and type(inner) is int and 0<=inner<=32
                and 0.<frame_tol<1.):
            raise ValueError("invalid spectral options")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(smooth=smooth,inner=inner,frame_tol=frame_tol)

    @torch.no_grad()
    def _prepare(self,p):
        s=self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if "total" in s:
            cfg=next(c for c in self.param_groups if any(q is p for q in c["params"]))
            if cfg["smooth"]:
                s.update(eye=torch.eye(min(s["entry"].shape),device=p.device,dtype=p.dtype),
                         frame=p.new_zeros(len(self.frame_fields)))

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
        if "frame" in s:
            z,rec=frame(z,s["eye"].double(),cfg["smooth"],cfg["inner"],cfg["frame_tol"])
            item=s["frame"]
            item[:6].add_(rec[:6])
            item[6:].copy_(torch.maximum(item[6:],rec[6:]))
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
        records=[s["frame"].tolist() for s in self.state.values() if "frame" in s]
        info=super().finish_task()
        info.update(frame=records,frame_fields=list(self.frame_fields))
        return info
