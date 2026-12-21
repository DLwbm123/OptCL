"""Diagnostic: apply matrix structure priors only to actual matrices."""
from pathlib import Path
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_row_dual_v276.optimizer import RowDual,AdaptiveMetric


class SeparateScale:
    @torch.no_grad()
    def _prepare(self,p):
        s=self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim<2:
            s["prior_scale"]=s["scale"]
            s["scale"]=p.new_ones(())
            s["vector_stats"]=p.new_zeros(4)

    def _kernel(self,active):
        for p,cfg in active:
            if p.ndim>=2:
                continue
            s=self.state[p]
            step=-.6823278038280193*cfg["lr"]*(cfg["vector_factor"] if s.get("previous",False) else 1.)
            d=torch.add(p,p.grad,alpha=step)-p
            old=torch.add(p,p.grad*s["prior_scale"],alpha=step)-p
            work=-(d*p.grad).sum()
            size=d.square().sum()
            s["vector_stats"].add_(torch.stack([size,work,old.square().sum(),-(old*p.grad).sum()]))
        super()._kernel(active)

    @torch.no_grad()
    def finish_task(self):
        rows=[]
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s=self.state.get(p,{})
                if "prior_scale" in s:
                    rows.append([p.numel(),float(s["prior_scale"]),float(s["audit"][0]),*s["vector_stats"].tolist()])
        info=super().finish_task()
        info.update(vectors=rows,vector_fields=["dim","old","count","sq","work","scaled_sq","scaled_work"])
        return info


class Separate(SeparateScale,AdaptiveMetric):
    pass


class SeparateRows(SeparateScale,RowDual):
    pass
