"""Use the number of completed stages for a parameter instead of measured exposure."""
from pathlib import Path
import sys
import math
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_competition_v257.optimizer import CompetitionMetric


class AgeMetric(CompetitionMetric):
    def __init__(self,params,lr=.1,*,increment=.25,**kwargs):
        if not math.isfinite(increment) or increment<0.:
            raise ValueError("invalid per-stage increment")
        super().__init__(params,lr,**kwargs)
        for cfg in self.param_groups:
            cfg.update(increment=increment)

    @torch.no_grad()
    def finish_task(self):
        active = [(p,cfg["increment"]) for cfg in self.param_groups for p in cfg["params"]
                  if p.ndim>=2 and "audit" in self.state[p]]
        info = super().finish_task()
        ages = []
        for (p,inc),(h,measured,_) in zip(active,info["masses"],strict=True):
            self.state[p]["cumulative"] = h+inc
            ages.append([h,inc,h+inc,measured])
        info["ages"] = ages
        del info["masses"]
        return info
