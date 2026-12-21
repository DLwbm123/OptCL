"""Govern the scale of structural evidence among exchangeable matrix shapes."""
from collections import defaultdict
from pathlib import Path
import math
import sys
import torch

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_split_v230.optimizer import SplitMetric


@torch.no_grad()
def pool(opt,pooling,half):
    if not (math.isfinite(half) and half>0. and 0.<=pooling<=1.):
        raise ValueError("invalid evidence controls")
    for cfg in opt.param_groups:
        cfg.update(pooling=pooling,half=half)
        groups = defaultdict(list)
        for p in cfg["params"]:
            if p.ndim>=2:
                groups[tuple(p.flatten(1).shape)].append(p)
        scores = []
        for rows in groups.values():
            ref = rows[0]
            values = torch.stack([opt.state[p]["score"].to(ref) for p in rows])
            center = values.median()
            for i,p in enumerate(rows):
                z = values[i]+pooling*(center-values[i]).clamp_min(0.)
                signal = z/(half+z)
                opt.state[p]["score"] = signal.to(p)
                scores.append(signal)
        for p in cfg["params"]:
            if p.ndim<2 and scores:
                opt.state[p]["score"] = torch.stack([z.to(p) for z in scores]).median()


class PooledMetric(SplitMetric):
    def __init__(self,params,lr=.1,*,pooling=1.,half=.125,**kwargs):
        super().__init__(params,lr,**kwargs)
        pool(self,pooling,half)
