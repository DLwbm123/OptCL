"""Check sign convention, descent and the observed matrix arithmetic on random networks."""
from types import SimpleNamespace as Args
from pathlib import Path
import json
import torch
from torch import nn
from shift import Matrix,normal,solve
from geometry import Metric


def single(rule):
    torch.manual_seed(233)
    model=nn.Sequential(nn.Conv2d(3,6,3,padding=1),nn.BatchNorm2d(6),nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),nn.Flatten(),*[nn.Linear(6,6) for _ in range(21)])
    for p in model:
        if isinstance(p,nn.Linear):
            nn.init.orthogonal_(p.weight)
    state=Args(job=[3,3,0,83101,1],task=Args(n_chunks=3),info=dict(train=[32,32]),batches=4,
               plan=dict(epochs=1,rate=.1,target=.0002,audit=[2]),rule=rule)
    bank=None
    checks=[]
    for stage in (0,1):
        opt=Matrix(model,state.task,state,stage,bank)
        for _ in range(4):
            v=model(torch.randn(8,3,5,5)).sum()
            if stage:
                v=v+model(torch.randn(3,3,5,5)).square().mean()
            opt.zero_grad()
            v.backward()
            opt.step()
        record=opt.finish()
        bank=state.bank
        assert (record["optimizer_history"]>0)==(rule=="stored")
        if stage:
            assert record["checks"]["violation"]<1.e-4 and opt.probe.norm()>0
            checks.append(record["checks"]["violation"])
    return dict(rule=rule,errors=checks)


def theorem():
    torch.manual_seed(23)
    outputs=[]
    for m,n in ((4,8),(15,6)):
        w=torch.randn(m,n,dtype=torch.float64)
        a,b=torch.randn(2,n,dtype=w.dtype)
        g=torch.randn_like(w)
        r=normal(w,a,b)
        assert torch.allclose(r,-normal(w,b,a))
        assert torch.allclose(r.sum(0),torch.zeros_like(a))
        if (g*r).sum()>0:
            g=-g
        step,stats=solve(g[None],-r[None],0.,Metric("cpu",w.dtype))
        x=step[0]
        c=w@(a-b)
        change=((c-c.mean())*(-x@((a+b)/2))).sum()
        assert stats[0,0] and change<=1e-9 and (g*x).sum()>=0
        outputs.append([float(change),float((g*x).sum())])
    return outputs


if __name__=="__main__":
    z=dict(networks=list(map(single,["stored","online"])),sign=theorem())
    Path("checks.json").write_text(json.dumps(z,indent=2)+"\n")
    print(z)
