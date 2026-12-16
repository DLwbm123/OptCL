"""Check the vector coefficient without using a dataset or evaluating a checkpoint."""
import copy
import json
from pathlib import Path
import torch
from trial import core,attach
from link import fraction


@torch.no_grad()
def compare(carry):
    torch.manual_seed(47111)
    model=torch.nn.Sequential(torch.nn.Linear(11,5),torch.nn.Linear(5,8))
    ref=copy.deepcopy(model)
    plan=dict(rate=.1,target=.0002)
    def build(net):
        states={}
        for p in net.parameters():
            if p.ndim==2:
                h=torch.eye(p.shape[1])/p.shape[1]
                b=core.cp.factor(h,1,.03)[0]
                states[p]=(p.clone(),b,h@b,torch.zeros_like(p)) if carry else (b,)
        return core.cp.Operator(net,1,plan,states,carry)
    a,b=build(model),build(ref)
    inspect=attach(a)
    error=0.
    for index in range(4):
        old=[p.clone() for p in ref.parameters()]
        for p,q in zip(model.parameters(),ref.parameters(),strict=True):
            p.grad=torch.randn_like(p)
            q.grad=p.grad.clone()
            if p.ndim==1:
                p.copy_(q)
        step=plan["rate"]*(.2 if index<2 else 1.)
        a.step(step)
        b.step(step)
        given=[]
        for v,w in zip(old,ref.parameters(),strict=True):
            if v.ndim>1:
                given.append((v-w).flatten())
        d=torch.cat(given)
        ratio=min(1.,float(d.norm())/(d.numel()**.5*plan["target"]*step/plan["rate"]))
        for p,q,w in zip(model.parameters(),ref.parameters(),old,strict=True):
            if p.ndim==2:
                assert torch.equal(p,q)
            else:
                error=max(error,float((p-w-ratio*(q-w)).abs().max()))
    report=inspect()
    assert error<1e-6 and 0<report["fraction"]<1
    return dict(carry=carry,maximum_error=error,**report)


if __name__=="__main__":
    assert fraction(torch.tensor([0.,.5,2.]),1).tolist()==[0.,.5,1.]
    checks=[compare(z) for z in (False,True)]
    Path("checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    print([(q["carry"],q["maximum_error"]) for q in checks])
