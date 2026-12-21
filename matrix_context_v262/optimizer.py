"""Enable dual averaging according to the structural evidence of the parameter group."""
from pathlib import Path
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_dual_v244.optimizer import DualMetric,LocalMetric


def factor(states,cfg):
    """Lower median of prior odds, bounded to the unit interval."""
    values = [states[p]["score"] for p in cfg["params"] if p.ndim>=2]
    if not values:
        return 0.
    z = torch.stack([x.to(values[0]) for x in values]).median()
    return float((cfg["prior"]*z).clamp(0.,1.))


class Context:
    def __init__(self,params,lr=.1,*,condition=True,**kwargs):
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(condition=condition,nominal=cfg["weight"])

    @torch.no_grad()
    def _prepare(self,p):
        s = self.state[p]
        if "audit" in s:
            return
        cfg = next(c for c in self.param_groups if any(q is p for q in c["params"]))
        if "context" not in cfg:
            cfg["context"] = factor(self.state,cfg) if cfg["condition"] else 1.
            cfg["weight"] = cfg["nominal"]*cfg["context"]
        if cfg["weight"]==0.:
            LocalMetric._prepare(self,p)
        else:
            super()._prepare(p)

    @torch.no_grad()
    def finish_task(self):
        info = super().finish_task()
        info["context"] = [c.pop("context",None) for c in self.param_groups]
        return info


class ContextMetric(Context,DualMetric):
    """Same update as the original dual rule for high group structure."""
