"""Allocate rank to meet an operator error budget before reducing protection."""
import math
from pathlib import Path
import sys
import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_error_v233.optimizer import ErrorMetric, innovation_error, sketch


def compress_to_budget(old,recent,cap,allowance):
    """Use the minimal effective rank among the admissible PSD truncations."""
    if old is None:
        assert recent.size(1)<=cap
        return recent,0.,0.
    joined = torch.cat((old,recent),1).double()
    spectrum,rotation = torch.linalg.eigh(joined.T@joined)
    need = max(1,int((spectrum>allowance).sum()))
    k = min(cap,joined.shape[0],need)
    retained = (joined@rotation[:,-k:]).to(recent).contiguous()
    omitted = float(spectrum[-k-1].clamp_min(0.)) if k<len(spectrum) else 0.
    actual = innovation_error(old,recent,retained)
    return retained,actual,omitted


class CapacityMetric(ErrorMetric):
    """A cap on each side of each matrix, independent of the task count."""
    def __init__(self,params,lr=.1,*,capacity=32,**kw):
        super().__init__(params,lr,**kw)
        for cfg in self.param_groups:
            if not isinstance(capacity,int) or capacity<cfg["rank"]:
                raise ValueError("the per-task rank must fit in the capacity")
            cfg.update(capacity=capacity)

    @torch.no_grad()
    def finish_task(self):
        self.invalidate()
        lines,steps,features,rows,rank_info,moments = [],[],[],[],[],[]
        size = 0
        for cfg in self.param_groups:
            for p in cfg["params"]:
                s = self.state.get(p,{})
                if "audit" not in s:
                    continue
                line = s["audit"].double().cpu()
                if not torch.isfinite(line).all() or not torch.isfinite(p).all():
                    raise ArithmeticError("nonfinite update")
                steps.append(int(line[0]))
                keep = dict(previous=True,score=s["score"])
                size += s["score"].nbytes
                if p.ndim>=2:
                    age = int(s.get("age",0))+1
                    d = p.flatten(1)-s["entry"]
                    contrast = s["contrast"]-(s["balance"]/line[0].item())*d
                    new_l,new_r,q = sketch(d,contrast,cfg["rank"],None,cfg["split"])
                    allowance = cfg["budget"]/(2.*max(cfg["penalty"],1.e-12)*age*(age-1)) if age>1 else 0.
                    a,dl,tail_l = compress_to_budget(s.get("left"),new_l,cfg["capacity"],allowance)
                    b,dr,tail_r = compress_to_budget(s.get("right"),new_r,cfg["capacity"],allowance)
                    el,er = s.get("errors",(0.,0.))
                    assert (el+er)*s["weight"]<=cfg["budget"]+1.e-8
                    if not all(math.isfinite(v) for v in [dl,dr,el,er]) or not torch.isfinite(s["bounds"]).all():
                        raise ArithmeticError("nonfinite error budget")
                    keep.update(left=a,right=b,errors=(el+dl,er+dr),age=age)
                    size += a.nbytes+b.nbytes+24
                    lines.append(line)
                    features.append([*map(int,d.shape),float(s["score"]),float(s["scale"]),
                                     *q.tolist(),float(a.square().sum()),float(b.square().sum())])
                    rows.append([s["weight"],el,er,dl,dr])
                    rank_info.append([age,a.size(1),b.size(1),allowance,tail_l,tail_r])
                    moments.append(s["bounds"].cpu())
                self.state[p] = keep
        if not steps:
            raise ValueError("no updates")
        total = torch.stack(lines).sum(0) if lines else torch.zeros(len(self.columns))
        stats = dict(blocks=len(lines),steps=max(steps),min_steps=min(steps),history_bytes=size,
                     totals=dict(zip(self.columns,total.tolist(),strict=True)),prior_stats=features,
                     prior_columns=["rows","cols","score","scale","left","right","raw",
                                    "agreement","carried_left","carried_right"])
        if moments:
            stats.update(omitted=rows,omitted_columns=["weight","left_before","right_before","left_new","right_new"],
                         ranks=rank_info,rank_columns=["age","left","right","allowance","tail_l","tail_r"])
            data = torch.stack(moments)
            stats["means"] = dict(zip(self.bound_names,(data[:,0].sum(0)/total[0]).tolist(),strict=True))
            stats["peaks"] = dict(zip(self.bound_names,data[:,1].amax(0).tolist(),strict=True))
        return stats
