"""Match both length and gradient work, altering the orthogonal component."""
from pathlib import Path
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_anchor_v240.optimizer import LocalMetric,unit
from matrix_split_v230.optimizer import SplitMetric


def matched(y,target,g):
    """Closest vector to y among vectors of specified norm and work."""
    normal = unit(g)
    parallel = normal*(target*normal).sum()
    width = torch.linalg.vector_norm(target-parallel)
    transverse = y-normal*(y*normal).sum()
    # Reproject once to suppress cancellation at nearly parallel proposals.
    transverse = transverse-normal*(transverse*normal).sum()
    speed = torch.linalg.vector_norm(transverse)
    valid = speed>1.e-5*torch.linalg.vector_norm(y)
    # On a nonunique ray retain the reference itself and count that fallback.
    value = parallel+transverse*(width/speed.clamp_min(1.e-30))
    return torch.where(valid,value,target),~valid


class DirectionControl(LocalMetric):
    names = ("matched","fallback","change_sq","protected_work","actual_work",
             "max_length","max_work")

    def __init__(self,params,lr=.1,*,match=True,**kwargs):
        # Use the exact v230 initialization, without pooling.
        SplitMetric.__init__(self,params,lr,**kwargs)
        for cfg in self.param_groups:
            assert cfg["guard"]
            cfg.update(match=match)

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim>=2:
            s["matching"] = p.new_zeros(len(self.names))

    def _local(self,w,g,h,radius,s,cfg):
        y,target,cost = super()._local(w,g,h,radius,s,cfg)
        if not cfg["match"] or s["coeffs"] is None:
            return y,target,cost
        step,fallback = matched(y,target,g)
        actual = (w+step)-w
        norm = torch.linalg.vector_norm
        scale = norm(y).clamp_min(1.e-20)
        err = (norm(actual)-norm(target)).abs()/scale
        loss = ((actual-target)*g).sum().abs()/(scale*norm(g)).clamp_min(1.e-25)
        z = s["matching"]
        z[:5].add_(torch.stack([torch.ones_like(err),fallback.to(err),(actual-target).square().sum(),
                                -(g*target).sum(),-(g*actual).sum()]))
        z[5:].copy_(torch.maximum(z[5:],torch.stack([err,loss])))
        return y,step,cost

    @torch.no_grad()
    def finish_task(self):
        rows = [s["matching"] for s in self.state.values() if "matching" in s]
        stats = super().finish_task()
        if rows:
            x = torch.stack(rows).double()
            val = torch.cat([x[:,:5].sum(0),x[:,5:].amax(0)])
            if not torch.isfinite(val).all():
                raise ArithmeticError("nonfinite matching")
            stats["matching"] = dict(zip(self.names,val.tolist(),strict=True))
        return stats
