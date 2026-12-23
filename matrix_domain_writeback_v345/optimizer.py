"""Match each possible alternative to the unchanged optimizer's realizable step."""
from pathlib import Path
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matrix_domain_directions_v333.optimizer import DirectionMetric,AdaptiveMetric,descent,matched


def errors(delta,target,g,size):
    return torch.stack([(delta.norm()-target.norm()).abs()/size,
                       ((delta-target)*g).sum().abs()/(size*g.norm()).clamp_min(1.e-25)])


def choose(w,x,b,y,g,size):
    plan,degenerate=matched(y,b,g)
    stored=(w+plan)-w
    residual=errors(stored,b,g,size)
    rejected=(residual.max()>=1.e-3)&~degenerate
    bad=degenerate|rejected
    use=torch.where(bad,x,plan)
    return use,degenerate,rejected,plan,residual


class RealizedMetric(DirectionMetric):
    diagnostics=("steps","degenerate","rejected","requested_sq","reverted_sq","changed_sq",
                 "pre_length","pre_work","original_length","original_work","result_length","result_work")

    @torch.no_grad()
    def _prepare(self,p):
        super()._prepare(p)
        s=self.state[p]
        if "rotation" in s and "realization" not in s:
            s["realization"]=p.new_zeros(len(self.diagnostics))

    def _local(self,w,g,h,radius,s,cfg):
        prop,original,cost=AdaptiveMetric._local(self,w,g,h,radius,s,cfg)
        if "rotation" not in s:
            return prop,original,cost
        rand,_=descent(prop,g,s["rotation"])
        end,_=descent(prop,g,s["unsplit"])
        b=(w+original)-w
        size=prop.norm().clamp_min(1.e-20)
        variants=[choose(w,original,b,v,g,size) for v in (prop,rand,end)]
        idx=self.policies.index(self.rule)
        if idx:
            step,degen,reject,candidate,pre=variants[idx-1]
        else:
            degen=reject=original.new_zeros((),dtype=torch.bool)
            step=original
            candidate=b
            pre=b.new_zeros(2)
        moved=(w+step)-w
        post=errors(moved,b,g,size)
        prior=errors(b,original,g,size)
        count=g.new_ones(())
        revert=degen|reject
        requested=(candidate-b).square().sum()
        shifted=(moved-b).square().sum()
        audit=s["realization"]
        audit[:6].add_(torch.stack([count,degen.to(g),reject.to(g),requested,requested*revert,shifted]))
        audit[6:].copy_(torch.maximum(audit[6:],torch.cat((pre,prior,post))))
        total=s["balance_check"]
        total[:-3].add_(torch.stack([count,revert.to(g),(g.norm()==0.).to(g),(b.norm()==0.).to(g),
            b.square().sum(),shifted,-(g*b).sum(),-(g*moved).sum(),
            *((v[3]-b).square().sum() for v in variants)]))
        total[-3:-1].copy_(torch.maximum(total[-3:-1],post))
        return prop,step,cost

    @torch.no_grad()
    def finish_task(self):
        records=[]
        for p in self.param_groups[0]["params"]:
            state=self.state[p]
            if "realization" in state:
                record=state["realization"]
                assert torch.isfinite(record).all()
                records.append([*p.flatten(1).shape,*record.tolist()])
        result=super().finish_task()
        if records:
            assert result["roundoff_pass"] and len(records)==result["blocks"]
            result.update(realized=records,realized_fields=["rows","cols",*self.diagnostics])
        return result
