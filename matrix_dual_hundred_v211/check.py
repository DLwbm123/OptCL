"""Exercise the grouped history with a selected epoch and a replaced tensor."""
import json
from pathlib import Path
import torch
from torch import nn
from trial import Grouped,TrainerAdapter


def test():
    torch.manual_seed(440)
    plan={"rate":.1,"target":.0002}
    mock=TrainerAdapter.__new__(TrainerAdapter)
    net=nn.Sequential(nn.Linear(12,19),nn.Tanh(),nn.Linear(19,5))
    mock.model=net
    mock.best=float("inf")
    mock.best_step=0
    mock.private=True
    mock.op=Grouped(list(net.parameters()),0,plan,"full",2,{})
    for i in range(4):
        net.zero_grad()
        logits=net(torch.randn(3,12))
        nn.functional.cross_entropy(logits,torch.tensor([2,1,0])).backward()
        mock.op.step(.1)
        if i%2:
            mock.validation(i)
    a=mock.selected
    b=mock.op.snapshot()
    p=net[0].weight
    assert mock.best_step==2 and not torch.equal(a[id(p)][1],b[id(p)][1])
    assert mock.op.finish()["steps"]==4
    shared=Grouped(list(net.parameters()),1,plan,"full",2,b)
    assert all(x.prior is not None for x in shared.rules)
    net[2]=nn.Linear(19,5)
    current=Grouped(list(net.parameters()),1,plan,"full",2,a)
    assert torch.equal(current.rules[0].prior[0],a[id(p)][1])
    assert current.rules[1].prior is None
    return dict(steps=4,selected=2,shared=2,private=1,replaced_tensor_has_no_history=True)


if __name__=="__main__":
    p=test()
    Path("checks.json").write_text(json.dumps(p,indent=2)+"\n")
    print(p)
