"""A separate evaluation copy after the complete action has already been chosen."""
from copy import deepcopy
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
par=Path.cwd().parent
sys.path[:0]=[str(par),str(par/"cifar100_deploy_v112")]
from cifar100_shift_v121 import run as original
from steering import Steering
from shifted import Moving
from switches import compare


def unit(x):
    return F.normalize(x.double(),dim=1)


@torch.no_grad()
def observe(controller,s,live):
    seq=controller.sequence
    original=controller.model
    k=original.fc.out_features-10
    t=k//10-1
    ids=seq.fit[t+1]
    risk=Moving(controller.base,controller.x,controller.labels,'move')
    src=unit(controller.x)
    ref=deepcopy(original).eval()
    old_params=[p for name,p in ref.named_parameters() if not name.startswith("fc.")]
    assert len(old_params)==len(controller.anchor)
    for r,q,(_,p0,j) in zip(old_params,controller.q,controller.anchor):
        r.copy_(q).lerp_(p0,(1.-s)*(1.-controller.a[j]))
    from response_optimizer.cifar import capture
    initial=capture(ref,seq.train,ids)[0]
    start,_,labels=seq.evaluate(controller.origin,t)
    def endpoint(model,current):
        current=unit(current)
        risk_values,(q,w,_,_)=risk.terms(current,detail=True)
        dev,_,y=seq.evaluate(model,t)
        assert torch.equal(y,labels)
        return dict(w=w,x=unit(dev)@q.T,shift=(current@q.T-src).mean(0)),risk_values
    a,la=endpoint(ref,initial)
    b,lb=endpoint(original,live)
    report=compare(unit(start),labels,a,b)
    for u,v in (("before",la),("after",lb)):
        values=controller.log["deploy"][u]
        assert all(abs(x-y)<1.e-9 for x,y in zip(values,v.tolist()))
    return report


class Observed(Steering):
    @torch.no_grad()
    def activate(self,s,slow,measure):
        # Training and the true readout remain unchanged. The training code never sees a loss here.
        live=super().activate(s,slow,measure)
        if self.model.fc.out_features>10:
            versions=[p._version for p in self.model.parameters()]
            with torch.random.fork_rng(devices=[0]):
                self.log["diagnostic"]=observe(self,s,live)
            assert versions==[p._version for p in self.model.parameters()]
        return live


def factory(seq,model,panel,ids,base,arm):
    assert arm=="move" and seq.split=="development"
    step=Observed(model,panel,lambda:seq.train.batches(ids))
    step.sequence=seq
    step.base=base
    step.mode=arm
    step.labels=seq.lut[seq.train.y[ids]]
    return step


if __name__=="__main__":
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    original.factory=factory
    original.main()
