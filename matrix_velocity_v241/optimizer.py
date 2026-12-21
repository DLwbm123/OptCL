"""Compare the momentum energy to the independent-noise benchmark."""
from pathlib import Path
import sys
import torch

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_anchor_v240.optimizer import LocalMetric


def damping(m2,scale,noise_floor,lower):
    ratio = m2/(scale*noise_floor).clamp_min(1.e-30)
    fraction = ratio.clamp(0.,1.)
    return (lower**2+(1.-lower**2)*fraction).sqrt(),ratio


class VelocityMetric(LocalMetric):
    """Keep the nominal radius for persistent motion and damp reversals."""
    names = ["energy","momentum","benchmark","ratio","multiplier","damped","initial","terminal"]

    def __init__(self,params,lr=.1,*,floor=.25,**kwargs):
        if not (0.<=floor<=1.):
            raise ValueError("invalid radius floor")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            if not cfg["guard"]:
                raise ValueError("descent guard required")
            cfg.update(floor=floor)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim>=2:
            s.update(mass=p.new_zeros(()),energy=p.new_zeros(()),
                     velocity=p.new_zeros(len(self.names)))

    def _local(self,w,g,h,radius,s,cfg):
        beta = cfg["beta"]
        g2 = g.square().sum()
        m2 = s["m"].square().sum()
        s["energy"].lerp_(g2,1.-beta)
        s["mass"].mul_(beta).add_(1.-beta)
        ref = ((1.-beta)/(1.+beta))*(2.-s["mass"])
        gain,ratio = damping(m2,s["energy"],ref,cfg["floor"])
        s["velocity"].add_(torch.stack([g2,m2,s["energy"]*ref,ratio,gain,(ratio<1.).to(g),
                                        gain*(s["audit"][0]<64.),(gain-s["velocity"][-1])/64.]))
        return super()._local(w,g,h,radius*gain,s,cfg)

    @torch.no_grad()
    def finish_task(self):
        rows = [s["velocity"] for s in self.state.values() if "velocity" in s]
        stats = super().finish_task()
        if rows:
            rows = torch.stack(rows)
            if not torch.isfinite(rows).all():
                raise ArithmeticError("invalid momentum statistics")
            stats.update(velocity=rows.tolist(),velocity_columns=list(self.names))
        return stats
