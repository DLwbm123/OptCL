"""Same-state orthogonal-component interventions for persistent matrix parameters."""
from pathlib import Path
import sys

import torch
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from matrix_split_v230.optimizer import descent, factors, sketch
from matrix_direction_v243.optimizer import matched
from matrix_transfer_context_v265.optimizer import AdaptiveMetric


def rotate(f,generator):
    """Independent random bases, with exactly the input column norms in real arithmetic."""
    noise=torch.randn(f.shape,dtype=torch.float64,generator=generator,device="cpu")
    q,_=torch.linalg.qr(noise,mode="reduced")
    x=f.double()
    y=(q.to(f.device)*x.norm(dim=0)).to(f)
    spec=torch.linalg.eigvalsh(x.T@x)
    obs=torch.linalg.eigvalsh(y.double().T@y.double())
    error=(obs-spec).abs().max()/spec.abs().max().clamp_min(1.e-25)
    return y,error


class DirectionMetric(AdaptiveMetric):
    policies=("true","proposal","random","endpoint")
    additive=("blocks_updated","fallback","zero_gradient","zero_target",
              "target_sq","changed_sq","real_work","actual_work",
              "proposal_change_sq","random_change_sq","endpoint_change_sq")
    extrema=("length_error","work_error","spectrum_error")

    def __init__(self,params,lr=.1,*,rule,seed,**kwargs):
        if rule not in self.policies:
            raise ValueError(rule)
        self.rule=rule
        self.source=torch.Generator(device="cpu").manual_seed(31_000_000+seed)
        super().__init__(params,lr,**kwargs)
        assert len(self.param_groups)==1 and self.param_groups[0]["split"]

    @torch.no_grad()
    def _prepare(self,p):
        s=self.state[p]
        if "audit" in s:
            return
        super()._prepare(p)
        if p.ndim<2 or "left" not in s:
            return
        assert s["coeffs"] is not None and "total" not in s
        w=p.flatten(1)
        cfg,=self.param_groups
        l,err1=rotate(s["left"],self.source)
        r,err2=rotate(s["right"],self.source)
        s["rotation"]=factors(l,r,cfg["penalty"],w)
        s["unsplit"]=factors(s["end_l"],s["end_r"],cfg["penalty"],w)
        s["balance_check"]=p.new_zeros(len(self.additive)+len(self.extrema))
        s["balance_check"][-1]=torch.maximum(err1,err2).to(p)
        s["rounding"]=p.new_zeros(6)

    def _local(self,w,g,h,radius,s,cfg):
        proposal,target,cost=super()._local(w,g,h,radius,s,cfg)
        if "rotation" not in s:
            return proposal,target,cost
        random,_=descent(proposal,g,s["rotation"])
        end,_=descent(proposal,g,s["unsplit"])
        steps=[(target,target.new_zeros((),dtype=torch.bool))]
        steps.extend(matched(z,target,g) for z in (proposal,random,end))
        step,fallback=steps[self.policies.index(self.rule)]
        actual=(w+step)-w
        raw=(w+target)-w
        gn,tn=g.norm(),target.norm()
        scale=proposal.norm().clamp_min(1.e-20)
        length=(actual.norm()-tn).abs()/scale
        work=((actual-target)*g).sum().abs()/(scale*gn).clamp_min(1.e-25)
        total=s["balance_check"]
        total[:-3].add_(torch.stack([torch.ones_like(gn),fallback.to(g),(gn==0).to(g),
            (tn==0).to(g),target.square().sum(),(actual-raw).square().sum(),
            -(g*target).sum(),-(g*actual).sum(),
            *((v-target).square().sum() for v,_ in steps[1:])]))
        total[-3:-1].copy_(torch.maximum(total[-3:-1],torch.stack([length,work])))
        # Shadows only. Keep the original real trajectory and the registered limits.
        diag=s["rounding"]
        diag[0].add_((torch.maximum(length,work)>=1.e-3).to(w))
        peaks=torch.stack([((step.norm()-tn).abs()/scale),
                           (((step-target)*g).sum().abs()/(scale*gn).clamp_min(1.e-25)),
                           (actual-step).norm()/scale,w.norm()/scale,
                           (actual-raw).norm()/scale])
        diag[1:].copy_(torch.maximum(diag[1:],peaks))
        return proposal,step,cost

    @torch.no_grad()
    def finish_task(self):
        cfg,=self.param_groups
        alternate={}
        stats=[]
        checks=[]
        for p in cfg["params"]:
            s=self.state[p]
            if p.ndim<2 or "audit" not in s:
                continue
            d=p.flatten(1)-s["entry"]
            left,right,_=sketch(d,None,cfg["rank"],(s.get("end_l"),s.get("end_r")),split=False)
            alternate[p]=left,right
            if "balance_check" in s:
                checks.append(dict(index=len(stats),shape=list(d.shape),scale=float(s["scale"]),
                                   row=s["rounding"].tolist()))
                stats.append(s["balance_check"].double())
        info=super().finish_task()
        extra=0
        for p,(left,right) in alternate.items():
            self.state[p].update(end_l=left,end_r=right)
            extra+=left.nbytes+right.nbytes
        info["endpoint_bytes"]=extra
        if stats:
            v=torch.stack(stats)
            if not torch.isfinite(v).all():
                raise ArithmeticError("nonfinite intervention")
            data=torch.cat((v[:,:-3].sum(0),v[:,-3:].amax(0)))
            detail=dict(zip(self.additive+self.extrema,data.tolist(),strict=True))
            assert detail["blocks_updated"]==info["blocks"]*info["steps"]
            failures=[]
            for check,obs in zip(checks,v[:,-3:].tolist(),strict=True):
                if max(obs)>=1.e-3 or max(check["row"][1:3])>=1.e-3:
                    entry=dict(**check,peaks=obs)
                    if (entry["shape"]!=[1,192] or obs[2]>=1.e-3
                            or max(check["row"][1:3])>=1.e-3):
                        print("rounding",entry,flush=True)
                        raise ArithmeticError(f"intervention tolerance {detail}")
                    failures.append(entry)
            # Preserve every violation as a strict failure, including the unchanged identity arm.
            info["roundoff_failures"]=failures
            info["roundoff_pass"]=not failures
            info["direction"]=detail
        return info
