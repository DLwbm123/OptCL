"""Check grouping, history transfer and masks before any accuracy runs."""
import copy
import json
import os
import torch
from torch import nn
from trial import Trainer,source,make_fixed,here
from batcher import Grouped
from matrix_signed_metric_v209.optimizer import MatrixOptimizer


def compare():
    torch.manual_seed(233)
    a=nn.Sequential(nn.Linear(8,8),nn.Tanh(),nn.Linear(8,8),nn.GELU(),nn.Linear(8,5)).double()
    b=copy.deepcopy(a)
    opt=MatrixOptimizer(a.parameters())
    bank={}
    error=0.
    for t in range(3):
        o=Grouped(list(b.parameters()),t,dict(rate=.1,target=.0002),"full",4,bank)
        for j in range(4):
            for p,q in zip(a.parameters(),b.parameters(),strict=True):
                p.grad=torch.randn_like(p)
                q.grad=p.grad.clone()
            opt.step()
            o.step(.1)
            error=max([error]+[float((p.detach()-q.detach()).abs().max()) for p,q in
                               zip(a.parameters(),b.parameters(),strict=True)])
        opt.finish_task()
        bank,stats=o.close()
        assert stats["max_energy_excess"]<1.e-7
    assert error<1.e-8
    return error


def test(kind,fixed,mode):
    torch.manual_seed(234)
    net=make_fixed(kind,494101,"cpu")
    bank={}
    for stage in range(2):
        k=0
        if not fixed:
            k=stage*10
            net.fc=nn.Linear(net.fc.in_features,k+10)
        old=net.fc.weight[:k].detach().clone()
        step=Trainer(net,stage,dict(rate=.1,target=.0002),mode,bank,None if fixed else k,36)
        for j in range(2):
            step.zero_grad()
            z=net(torch.randn(2,3,96,96))[:,k:]
            nn.functional.cross_entropy(z,torch.tensor([1,2])).backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            step.step()
        assert torch.equal(old,net.fc.weight[:k])
        bank,s=step.export()
        assert s["carried"]==(s["matrices"]-int(not fixed) if stage else 0)
        assert s["max_length_error"]<1.e-4 and s["max_energy_excess"]<1.e-3
    return dict(model=kind,fixed=fixed,mode=mode,matrices=s["matrices"],carried=s["carried"],
                bytes=s["state"],energy=s["max_energy_excess"],length=s["max_length_error"])


if __name__=="__main__":
    os.chdir(source)
    torch.set_num_threads(1)
    z=dict(eager_error=compare(),checks=[test(k,f,r) for k in ("cnn","transformer")
                                       for f in (True,False) for r in ("full","length")])
    (here/"checks.json").write_text(json.dumps(z,indent=2,allow_nan=False)+"\n")
    print(z)
