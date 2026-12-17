"""Check that later rejected epochs cannot leak into the carried profile."""
import json
from pathlib import Path
import torch
from torch import nn
from trial import Operator,TrainerAdapter
from native import exposure


def check():
    torch.manual_seed(110)
    fake=TrainerAdapter.__new__(TrainerAdapter)
    fake.model=nn.Sequential(nn.Linear(8,6),nn.ReLU(),nn.Linear(6,3))
    fake.private=True
    fake.best=float("inf")
    fake.best_step=0
    fake.snapshot=None
    plan=dict(rate=.1,target=.0002)
    fake.op=Operator(fake.model,0,plan,"drift",2,None)
    first=[]
    for i in range(4):
        x=torch.randn(4,8)
        y=torch.randint(3,(4,))
        fake.model.zero_grad()
        nn.functional.cross_entropy(fake.model(x),y).backward()
        if i<2:
            first.append(exposure(fake.model[0].weight.grad[None]))
        fake.op.step(.1)
        if i in [1,3]:
            fake.validation(float(i))
    assert fake.op.calls==4 and fake.best_step==2
    q=fake.snapshot[0]
    assert torch.equal(q,sum(first)/2)
    assert not torch.equal(q,fake.op.rules[0].export(4))
    for p,best in zip(fake.model.parameters(),fake.saved,strict=True):
        p.detach().copy_(best)
    second=Operator(fake.model,1,plan,"drift",2,fake.snapshot)
    assert torch.equal(second.rules[0].prior,q)
    assert all(x.mode=="drift" for x in second.rules)
    return dict(best=2,attempted=4,history_step=2,matches_selected=True,excludes_later=True)


if __name__=="__main__":
    z=check()
    Path("checks.json").write_text(json.dumps(z,indent=2)+"\n")
    print(z)
